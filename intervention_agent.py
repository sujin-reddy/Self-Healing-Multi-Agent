"""intervention_agent.py - PulseGrid AI Intervention Intelligence Agent (Intervention Agent).

Question it answers:  "Did the response to this incident actually work?"

Flow:  before reading + action taken + after reading
       -> per-metric check against domain_config limits (deterministic)
       -> outcome status: resolved | partially_resolved | unresolved | unverified
       -> attribution (who acted), remaining risks, recommended follow-ups
       -> short explanation (LLM optional, rule-based fallback)
       -> stored in table `intervention_outcomes` (linked to intervention_memory)

SAFETY RULES (same spirit as the rest of PulseGrid):
  * The LLM NEVER decides the outcome status. Code does. The LLM only writes the explanation.
  * Recommendations are NEVER executed. Every follow-up has executed=False.
  * No post-action data  ->  status is "unverified". Never guessed.
  * Simulated / replayed data does not change precedent scores (unless PULSEGRID_SCORE_SIMULATED=1).
  * Credit is "possible", never "proven" (there is no counterfactual baseline).

Env switches (all optional):
  PULSEGRID_DISABLE_LLM=1          no LLM calls anywhere (shared with nodes.py)
  PULSEGRID_INTERVENTION_LLM=0     rule-based explanation only (saves ~40 s per incident on CPU)
  PULSEGRID_SCORE_SIMULATED=1      let simulated/replayed outcomes adjust precedent scores (demo only)

Thresholds below (IMPROVEMENT_MIN, NEAR_HEADROOM, score deltas) are illustrative, not calibrated.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from collections import Counter
from contextlib import closing
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from db_memory import get_connection, get_past_interventions
from domain_config import DOMAIN_REGISTRY, get_domain_config, get_sim_range

logger = logging.getLogger("pulsegrid.intervention")

AGENT_NAME = "Intervention Intelligence"
AGENT_CODE = "VERIFY"

OUTCOME_STATUSES = ("resolved", "partially_resolved", "unresolved", "unverified")
ACTION_SOURCES = ("control_system", "pulsegrid_plan", "operator_manual", "none")
APPROVAL_STATUSES = ("auto_executed", "approved", "rejected", "pending_approval", "not_applicable")
DATA_LABELS = ("measured", "replayed", "simulated")

IMPROVEMENT_MIN = 0.25      # >=25% of the way back to the limit counts as "partial"
NEAR_HEADROOM = 0.20        # recovered but within 20% of the limit-to-nominal distance = "near threshold"

SCORE_DELTA = {"resolved": 0.04, "partially_resolved": -0.05, "unresolved": -0.30, "unverified": 0.0}
FEEDBACK_DELTA = {"helped": 0.01, "did_not_help": -0.20}
REJECTED_SCORE_CEILING = 0.2    # rejected precedents are stored at 0.2; never adjusted

NOTE_NOT_EXECUTED = "Recommendations only. Nothing was sent to real equipment."


# ----------------------------------------------------------------------
# Helpers: telemetry + threshold rules
# ----------------------------------------------------------------------
def _flat_metrics(telemetry: Any) -> Dict[str, float]:
    """Return {metric: float} from either {"metrics": {...}} or a flat dict."""
    if not isinstance(telemetry, dict):
        return {}
    src = telemetry.get("metrics") if isinstance(telemetry.get("metrics"), dict) else telemetry
    out: Dict[str, float] = {}
    for k, v in src.items():
        if k in ("substation_id", "device_id", "domain"):
            continue
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[str(k)] = float(v)
    return out


def _device_id(telemetry: Any) -> str:
    if isinstance(telemetry, dict):
        return str(telemetry.get("device_id") or telemetry.get("substation_id") or "UNKNOWN")
    return "UNKNOWN"


def _violation(rule: Dict[str, Any], val: float) -> Optional[Dict[str, Any]]:
    """Which limit (primary or secondary) does `val` break? None if inside limits."""
    op = rule.get("op", ">")
    t = float(rule.get("value", 0.0))
    if (op == ">" and val > t) or (op == "<" and val < t):
        return {
            "threshold": t, "op": op, "label": rule.get("label", ""),
            "anomaly_type": rule.get("anomaly_type", "general_anomaly"),
            "risk_level": rule.get("risk_level", "low"),
        }
    if "secondary_op" in rule and "secondary_value" in rule:
        sop = rule["secondary_op"]
        st = float(rule["secondary_value"])
        if (sop == ">" and val > st) or (sop == "<" and val < st):
            return {
                "threshold": st, "op": sop, "label": rule.get("secondary_label", rule.get("label", "")),
                "anomaly_type": rule.get("secondary_anomaly_type", rule.get("anomaly_type", "general_anomaly")),
                "risk_level": rule.get("secondary_risk_level", rule.get("risk_level", "low")),
            }
    return None


def _nominal_mid(rule: Dict[str, Any]) -> Optional[float]:
    rng = rule.get("sim_nominal_range")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        return (float(rng[0]) + float(rng[1])) / 2.0
    return None


# ----------------------------------------------------------------------
# Per-metric evaluation (deterministic)
# ----------------------------------------------------------------------
def _eval_metric(name: str, rule: Dict[str, Any], before: Optional[float], after: Optional[float]) -> Dict[str, Any]:
    vb = _violation(rule, before) if before is not None else None
    row: Dict[str, Any] = {
        "metric": name, "label": (vb or {}).get("label") or rule.get("label", name),
        "unit": rule.get("unit", ""), "before": before, "after": after,
        "threshold": None, "op": None, "status": "unverified", "recovery_pct": None,
        "worsened": False, "near_threshold": False, "reason": "",
    }
    if vb is None:
        row["reason"] = "before reading missing or not in breach; cannot judge"
        return row
    t, op = vb["threshold"], vb["op"]
    row["threshold"], row["op"] = t, op
    if after is None:
        row["reason"] = "no post-action reading for this metric"
        return row

    va = _violation(rule, after)
    if va is None:
        row["status"] = "resolved"
        row["recovery_pct"] = 100.0
        row["reason"] = "back inside limit"
        mid = _nominal_mid(rule)
        if mid is not None and abs(mid - t) > 0:
            row["near_threshold"] = (abs(after - t) / abs(mid - t)) < NEAR_HEADROOM
        return row

    if va["op"] != op or va["threshold"] != t:
        row["status"] = "unresolved"
        row["worsened"] = True
        row["reason"] = "overshot and now breaks the opposite limit"
        return row

    direction = -1.0 if op == ">" else 1.0
    progress = direction * (after - before) / abs(before - t)
    row["recovery_pct"] = round(progress * 100.0, 1)
    if progress >= IMPROVEMENT_MIN:
        row["status"] = "partially_resolved"
        row["reason"] = "improved but still outside limit"
    else:
        row["status"] = "unresolved"
        row["worsened"] = progress < 0
        row["reason"] = "moved further from the limit" if progress < 0 else "little or no change"
    return row


def _new_breaches(thresholds: Dict[str, Any], before_m: Dict[str, float], after_m: Dict[str, float],
                  breached: List[str]) -> List[Dict[str, Any]]:
    """Metrics that were fine before the action but break a limit after it (secondary effects)."""
    out: List[Dict[str, Any]] = []
    for name, rule in thresholds.items():
        if name in breached or name not in after_m:
            continue
        if _violation(rule, after_m[name]) is None:
            continue
        if name in before_m and _violation(rule, before_m[name]) is not None:
            continue  # was already breaking a limit before; not caused by the action
        out.append({"metric": name, "after": after_m[name], "label": rule.get("label", name),
                    "unit": rule.get("unit", "")})
    return out


def _overall(rows: List[Dict[str, Any]], approval_status: str, have_after: bool) -> Tuple[str, str]:
    if approval_status == "pending_approval":
        return "unverified", "awaiting operator approval - action not executed yet"
    n = len(rows)
    if n == 0:
        return "unverified", "no breached metric to evaluate"
    if not have_after:
        return "unverified", "no post-action telemetry supplied"
    c = Counter(r["status"] for r in rows)
    x = c["unverified"]
    if x == n:
        return "unverified", "no usable post-action readings for the breached metrics"
    if c["resolved"] == n:
        return "resolved", f"all {n} breached metric(s) are back inside limits"
    if c["unresolved"] == n - x:
        extra = f"; {x} could not be checked" if x else ""
        return "unresolved", f"breached metric(s) still outside limits{extra}"
    return "partially_resolved", (
        f"{c['resolved']} resolved, {c['partially_resolved']} improved, "
        f"{c['unresolved']} unresolved, {x} unverified (of {n})"
    )


def _attribution(action_source: str, approval_status: str) -> str:
    if approval_status == "rejected":
        return "not_executed"
    if approval_status == "pending_approval":
        return "awaiting_approval"
    if action_source in ("control_system", "pulsegrid_plan", "operator_manual"):
        return action_source
    return "no_action_recorded"


def _credit(attribution: str, status: str) -> str:
    """'possible' only for PulseGrid's own approved/auto plan that helped. Never 'proven'."""
    if attribution == "pulsegrid_plan" and status in ("resolved", "partially_resolved"):
        return "possible"
    return "none"


_ATTRIBUTION_TEXT = {
    "control_system": "The existing control system acted; PulseGrid takes no credit.",
    "pulsegrid_plan": "PulseGrid's plan was executed. Credit is possible but not proven (no baseline).",
    "operator_manual": "An operator acted manually; PulseGrid takes no credit.",
    "no_action_recorded": "No action was recorded, so any change is not attributed to PulseGrid.",
    "not_executed": "The plan was rejected and not executed.",
    "awaiting_approval": "The plan is waiting for operator approval.",
}


# ----------------------------------------------------------------------
# Follow-ups, risks, explanation
# ----------------------------------------------------------------------
def _precedents(domain: str, anomaly_type: str, exclude_action: str) -> List[Dict[str, Any]]:
    try:
        try:
            past = get_past_interventions(anomaly_type=anomaly_type, limit=4, domain=domain)
        except TypeError:  # older db_memory without domain scoping
            past = get_past_interventions(anomaly_type=anomaly_type, limit=4)
    except Exception as exc:  # DB trouble must never break evaluation
        logger.warning("Precedent lookup failed: %s", exc)
        return []
    out = []
    seen = {exclude_action.strip().lower()} if exclude_action else set()
    for p in past:
        act = str(p.get("action_taken") or "")
        key = act.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append({"id": p.get("id"), "action": act, "score": p.get("outcome_score")})
        if len(out) == 2:
            break
    return out


def _remaining_risks(rows: List[Dict[str, Any]], new_breaches: List[Dict[str, Any]], data_label: str) -> List[str]:
    risks: List[str] = []
    for r in rows:
        u = f" {r['unit']}" if r["unit"] else ""
        if r["status"] in ("unresolved", "partially_resolved") and r["after"] is not None:
            tag = " (getting worse)" if r["worsened"] else ""
            risks.append(f"{r['metric']} still outside limit: {r['after']:g}{u} vs {r['op']} {r['threshold']:g}{u}{tag}")
        elif r["status"] == "resolved" and r["near_threshold"]:
            risks.append(f"{r['metric']} recovered but sits close to its limit ({r['after']:g}{u})")
        elif r["status"] == "unverified":
            risks.append(f"{r['metric']} outcome could not be verified")
    for b in new_breaches:
        u = f" {b['unit']}" if b["unit"] else ""
        risks.append(f"New breach after the action: {b['metric']} = {b['after']:g}{u}")
    if data_label != "measured":
        risks.append(f"Evidence is {data_label}, not a measured real-world result")
    return risks


def _follow_ups(status: str, attribution: str, approval_status: str, risk_level: str,
                rows: List[Dict[str, Any]], new_breaches: List[Dict[str, Any]],
                precedents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def item(action: str, reason: str, needs_approval: bool, source: str = "rule", pid: Any = None) -> Dict[str, Any]:
        d = {"action": action, "reason": reason, "requires_approval": needs_approval,
             "executed": False, "source": source}
        if pid is not None:
            d["precedent_id"] = pid
        return d

    out: List[Dict[str, Any]] = []
    if approval_status == "pending_approval":
        out.append(item("Operator: approve or reject the proposed plan", "plan has not been executed yet", False))
        return out
    if approval_status == "rejected":
        out.append(item("Operator: choose an alternative action or accept the risk explicitly",
                        "the proposed plan was rejected", False))
    if status == "resolved":
        out.append(item("Keep monitoring this device for the next 10 readings",
                        "confirm the breach does not repeat", False))
    elif status == "partially_resolved":
        out.append(item("Re-check the device on the next reading and escalate if progress stalls",
                        "some metrics are still outside limits", False))
    elif status == "unresolved":
        out.append(item("Escalate to a human operator now",
                        "the response did not bring the breached metric(s) back inside limits", True))
    elif status == "unverified" and approval_status != "rejected":
        out.append(item("Collect post-action telemetry before judging the response",
                        "no usable after-reading", False))
    for r in rows:
        if r["status"] == "resolved" and r["near_threshold"]:
            out.append(item(f"Review the margin on {r['metric']}", "recovered but close to its limit", False))
    for b in new_breaches:
        out.append(item(f"Investigate the new breach on {b['metric']}",
                        "possible side effect of the action", True))
    if status in ("unresolved", "partially_resolved"):
        for p in precedents:
            out.append(item(p["action"], f"past approved action for this anomaly type (score {p['score']:.2f})"
                            if isinstance(p.get("score"), (int, float)) else "past approved action",
                            True, "precedent", p.get("id")))
    return out


def _fallback_explanation(rep: Dict[str, Any]) -> str:
    parts = [f"Outcome: {rep['outcome_status'].replace('_', ' ')} ({rep['outcome_reason']})."]
    parts.append(_ATTRIBUTION_TEXT.get(rep["attribution"], ""))
    if rep["remaining_risks"]:
        parts.append("Main remaining risk: " + rep["remaining_risks"][0] + ".")
    return " ".join(p for p in parts if p)


async def enrich_with_llm(report: Dict[str, Any]) -> Dict[str, Any]:
    """Replace the rule-based explanation with a short LLM one. Never touches the status."""
    if os.environ.get("PULSEGRID_INTERVENTION_LLM", "1") == "0":
        return report
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from nodes import _get_llm  # raises if PULSEGRID_DISABLE_LLM=1

        facts = {
            "outcome_status": report["outcome_status"], "reason": report["outcome_reason"],
            "action_taken": report["action_taken"], "who_acted": report["attribution"],
            "metrics": [{k: m[k] for k in ("metric", "before", "after", "threshold", "status")}
                        for m in report["evidence"]["metrics"]],
            "remaining_risks": report["remaining_risks"],
        }
        prompt = (
            "Explain this incident outcome in 2-3 short, simple sentences.\n"
            f"Facts (final, do not change them):\n{json.dumps(facts, default=str)}\n"
            "Rules: do not change the outcome status; do not invent numbers; do not say any action "
            "was executed other than action_taken; do not claim PulseGrid caused the result."
        )
        llm = _get_llm()
        resp = await llm.ainvoke([
            SystemMessage(content="You are a careful infrastructure operations reviewer. Be brief and factual."),
            HumanMessage(content=prompt),
        ])
        text = str(resp.content).strip()
        if len(text) >= 10:
            report["explanation"] = text
            report["explanation_source"] = "llm"
    except Exception as exc:
        logger.warning("Intervention LLM explanation unavailable; keeping rule-based text: %s", exc)
    return report


# ----------------------------------------------------------------------
# Main evaluation (sync, deterministic)
# ----------------------------------------------------------------------
def build_report(
    *,
    domain: str,
    before_telemetry: Dict[str, Any],
    after_telemetry: Optional[Dict[str, Any]] = None,
    breached_metrics: Optional[List[str]] = None,
    action_taken: Optional[str] = None,
    action_source: str = "pulsegrid_plan",
    approval_status: str = "auto_executed",
    data_label: str = "simulated",
    incident_id: Optional[str] = None,
    diagnosis: Optional[str] = None,
) -> Dict[str, Any]:
    """Judge whether the response worked. Pure rules - no LLM, no DB writes."""
    cfg = get_domain_config(domain)
    thresholds = cfg.metric_thresholds
    before_m = _flat_metrics(before_telemetry)
    after_m = _flat_metrics(after_telemetry) if after_telemetry else {}
    have_after = bool(after_m)

    if action_source not in ACTION_SOURCES:
        action_source = "none"
    if approval_status == "pending":
        approval_status = "pending_approval"
    if data_label not in DATA_LABELS:
        data_label = "simulated"
    if not action_taken:
        action_source = "none"

    breached = [m for m in (breached_metrics or []) if m in thresholds]
    if not breached:
        breached = [m for m, rule in thresholds.items()
                    if m in before_m and _violation(rule, before_m[m]) is not None]

    rows = [_eval_metric(m, thresholds[m], before_m.get(m), after_m.get(m)) for m in breached]
    new_b = _new_breaches(thresholds, before_m, after_m, breached) if have_after else []

    status, reason = _overall(rows, approval_status, have_after)
    if status == "resolved" and new_b:
        status = "partially_resolved"
        reason += f"; but {len(new_b)} new breach(es) appeared after the action"

    # anomaly type / risk from the limits that were actually broken before
    anomaly_type, risk_level = "general_anomaly", "low"
    for m in breached:
        v = _violation(thresholds[m], before_m[m]) if m in before_m else None
        if v:
            if anomaly_type == "general_anomaly":
                anomaly_type = v["anomaly_type"]
            if v["risk_level"] == "high":
                risk_level = "high"

    attribution = _attribution(action_source, approval_status)
    precedents = _precedents(domain, anomaly_type, action_taken or "") if breached else []
    remaining = _remaining_risks(rows, new_b, data_label)
    follow = _follow_ups(status, attribution, approval_status, risk_level, rows, new_b, precedents)

    report: Dict[str, Any] = {
        "incident_id": incident_id or uuid.uuid4().hex[:12],
        "domain": domain, "device_id": _device_id(before_telemetry),
        "anomaly_type": anomaly_type, "risk_level": risk_level, "diagnosis": diagnosis or "",
        "action_taken": action_taken or "", "action_source": action_source,
        "approval_status": approval_status, "attribution": attribution,
        "pulsegrid_credit": _credit(attribution, status),
        "outcome_status": status, "outcome_reason": reason, "data_label": data_label,
        "evidence": {"metrics": rows, "new_breaches": new_b},
        "secondary_effects": new_b, "remaining_risks": remaining,
        "recommended_follow_up": follow, "precedents": precedents,
        "explanation": "", "explanation_source": "fallback",
        "note": NOTE_NOT_EXECUTED,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    report["explanation"] = _fallback_explanation(report)
    return report


# ----------------------------------------------------------------------
# Storage (new table; existing intervention_memory is only touched for score updates)
# ----------------------------------------------------------------------
def init_outcomes_table() -> None:
    with closing(get_connection()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS intervention_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                incident_id TEXT UNIQUE,
                intervention_id INTEGER,
                domain TEXT, device_id TEXT, anomaly_type TEXT, risk_level TEXT, diagnosis TEXT,
                action_taken TEXT, action_source TEXT, approval_status TEXT,
                attribution TEXT, pulsegrid_credit TEXT,
                outcome_status TEXT, outcome_reason TEXT, data_label TEXT,
                evidence_json TEXT, remaining_risks_json TEXT, follow_up_json TEXT, precedents_json TEXT,
                explanation TEXT, explanation_source TEXT,
                operator_feedback TEXT,
                score_before REAL, score_after REAL, score_note TEXT,
                created_at TEXT, updated_at TEXT
            );
            """
        )
        conn.commit()


def _scoring_allowed(data_label: str) -> bool:
    return data_label == "measured" or os.environ.get("PULSEGRID_SCORE_SIMULATED") == "1"


def _apply_score(conn, outcome_id: int) -> None:
    """Recompute the linked precedent's score from its ORIGINAL score (idempotent, no compounding)."""
    row = conn.execute("SELECT * FROM intervention_outcomes WHERE id = ?", (outcome_id,)).fetchone()
    if row is None:
        return
    iid = row["intervention_id"]
    if iid is None:
        conn.execute("UPDATE intervention_outcomes SET score_note = ? WHERE id = ?",
                     ("no linked precedent; score unchanged", outcome_id))
        return
    mem = conn.execute("SELECT outcome_score FROM intervention_memory WHERE id = ?", (iid,)).fetchone()
    if mem is None:
        conn.execute("UPDATE intervention_outcomes SET score_note = ? WHERE id = ?",
                     ("linked precedent not found; score unchanged", outcome_id))
        return
    current = float(mem["outcome_score"])
    base = row["score_before"] if row["score_before"] is not None else current
    if base <= REJECTED_SCORE_CEILING + 1e-9:
        conn.execute("UPDATE intervention_outcomes SET score_before = ?, score_after = ?, score_note = ? WHERE id = ?",
                     (base, current, "rejected precedent; never adjusted", outcome_id))
        return
    allowed = _scoring_allowed(row["data_label"])
    delta = SCORE_DELTA.get(row["outcome_status"], 0.0) if allowed else 0.0
    delta += FEEDBACK_DELTA.get(row["operator_feedback"] or "", 0.0)
    new = round(max(0.0, min(1.0, base + delta)), 3)
    if new != current:
        conn.execute("UPDATE intervention_memory SET outcome_score = ? WHERE id = ?", (new, iid))
    note = f"{base:.2f} -> {new:.2f}" if new != base else "unchanged"
    if not allowed:
        note += f" (outcome not applied: {row['data_label']} data)"
    conn.execute("UPDATE intervention_outcomes SET score_before = ?, score_after = ?, score_note = ? WHERE id = ?",
                 (base, new, note, outcome_id))


def save_report(report: Dict[str, Any], intervention_id: Optional[int] = None) -> int:
    """Insert, or update if this incident_id already exists (e.g. re-evaluated after approval)."""
    init_outcomes_table()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vals = (
        intervention_id, report["domain"], report["device_id"], report["anomaly_type"], report["risk_level"],
        report.get("diagnosis", ""), report["action_taken"], report["action_source"], report["approval_status"],
        report["attribution"], report["pulsegrid_credit"], report["outcome_status"], report["outcome_reason"],
        report["data_label"], json.dumps(report["evidence"], default=str),
        json.dumps(report["remaining_risks"]), json.dumps(report["recommended_follow_up"], default=str),
        json.dumps(report["precedents"], default=str), report["explanation"], report["explanation_source"],
    )
    with closing(get_connection()) as conn:
        existing = conn.execute("SELECT id, intervention_id FROM intervention_outcomes WHERE incident_id = ?",
                                (report["incident_id"],)).fetchone()
        if existing:
            oid = existing["id"]
            link = intervention_id if intervention_id is not None else existing["intervention_id"]
            conn.execute(
                """UPDATE intervention_outcomes SET intervention_id=?, domain=?, device_id=?, anomaly_type=?,
                   risk_level=?, diagnosis=?, action_taken=?, action_source=?, approval_status=?, attribution=?,
                   pulsegrid_credit=?, outcome_status=?, outcome_reason=?, data_label=?, evidence_json=?,
                   remaining_risks_json=?, follow_up_json=?, precedents_json=?, explanation=?,
                   explanation_source=?, updated_at=? WHERE id=?""",
                (link,) + vals[1:] + (now, oid),
            )
        else:
            cur = conn.execute(
                """INSERT INTO intervention_outcomes (incident_id, intervention_id, domain, device_id, anomaly_type,
                   risk_level, diagnosis, action_taken, action_source, approval_status, attribution, pulsegrid_credit,
                   outcome_status, outcome_reason, data_label, evidence_json, remaining_risks_json, follow_up_json,
                   precedents_json, explanation, explanation_source, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (report["incident_id"],) + vals + (report["created_at"], now),
            )
            oid = cur.lastrowid
        _apply_score(conn, oid)
        conn.commit()
    return int(oid)


def _row_to_report(row) -> Dict[str, Any]:
    d = dict(row)
    d["evidence"] = json.loads(d.pop("evidence_json") or "{}")
    d["remaining_risks"] = json.loads(d.pop("remaining_risks_json") or "[]")
    d["recommended_follow_up"] = json.loads(d.pop("follow_up_json") or "[]")
    d["precedents"] = json.loads(d.pop("precedents_json") or "[]")
    d["outcome_id"] = d.pop("id")
    d["secondary_effects"] = d["evidence"].get("new_breaches", [])
    d["note"] = NOTE_NOT_EXECUTED
    return d


def get_report(outcome_id: int) -> Optional[Dict[str, Any]]:
    init_outcomes_table()
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT * FROM intervention_outcomes WHERE id = ?", (outcome_id,)).fetchone()
    return _row_to_report(row) if row else None


def list_reports(domain: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    init_outcomes_table()
    sql, args = "SELECT * FROM intervention_outcomes", []
    if domain:
        sql += " WHERE domain = ?"
        args.append(domain)
    sql += " ORDER BY id DESC LIMIT ?"
    args.append(int(limit))
    with closing(get_connection()) as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_to_report(r) for r in rows]


def record_operator_feedback(outcome_id: int, feedback: str) -> Optional[Dict[str, Any]]:
    """feedback: 'helped' | 'did_not_help'. Re-scores the linked precedent (idempotent)."""
    if feedback not in FEEDBACK_DELTA:
        raise ValueError("feedback must be 'helped' or 'did_not_help'")
    init_outcomes_table()
    with closing(get_connection()) as conn:
        conn.execute("UPDATE intervention_outcomes SET operator_feedback = ?, updated_at = ? WHERE id = ?",
                     (feedback, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), outcome_id))
        _apply_score(conn, outcome_id)
        conn.commit()
    return get_report(outcome_id)


# ----------------------------------------------------------------------
# Demo / test helper: SIMULATED post-action readings (always labelled "simulated")
# ----------------------------------------------------------------------
_FRACTION = {"partial": 0.5, "unresolved": 0.05, "worsened": -0.15}


def simulate_post_action(before_telemetry: Dict[str, Any], domain: str, outcome: str) -> Dict[str, Any]:
    """Make a fake 'after' reading. outcome: resolved | partial | unresolved | worsened.

    Only the breached metrics move; every other metric is copied unchanged.
    """
    if outcome not in ("resolved", "partial", "unresolved", "worsened"):
        raise ValueError("outcome must be resolved|partial|unresolved|worsened")
    thresholds = get_domain_config(domain).metric_thresholds
    before_m = _flat_metrics(before_telemetry)
    after = dict(before_m)
    for name, rule in thresholds.items():
        if name not in before_m:
            continue
        v = _violation(rule, before_m[name])
        if v is None:
            continue
        t, b = v["threshold"], before_m[name]
        if outcome == "resolved":
            mid = _nominal_mid(rule)
            after[name] = mid if mid is not None else (t - 0.1 * abs(t) if v["op"] == ">" else t + 0.1 * abs(t))
        else:
            f = _FRACTION[outcome]
            after[name] = b - f * (b - t) if v["op"] == ">" else b + f * (t - b)
        after[name] = round(after[name], 3)
    return {"device_id": _device_id(before_telemetry), "domain": domain, "metrics": after}


def make_demo_telemetry(domain: str, outcome: str, metric: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (before, after) for a demo incident on one metric of the domain."""
    cfg = get_domain_config(domain)
    names = list(cfg.metric_thresholds)
    target = metric if metric in cfg.metric_thresholds else names[0]
    metrics: Dict[str, float] = {}
    for name, rule in cfg.metric_thresholds.items():
        lo, hi = get_sim_range(rule, spike=(name == target))
        metrics[name] = round((float(lo) + float(hi)) / 2.0, 3)
    prefix = (cfg.device_id_prefixes or ["UNIT"])[0]
    before = {"device_id": f"{prefix}-01", "domain": domain, "metrics": metrics}
    return before, simulate_post_action(before, domain, outcome)


# ----------------------------------------------------------------------
# LangGraph node (thin wrapper)
# ----------------------------------------------------------------------
def _approval_from_state(state: Dict[str, Any]) -> str:
    if state.get("approval_status"):
        return str(state["approval_status"])
    if state.get("control_system_action"):
        return "not_applicable"
    if state.get("status") == "pending_approval":
        return "pending_approval"
    return "auto_executed"


async def intervention_evaluation_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Graph node: intervene -> evaluate -> END. Only reached when an anomaly was detected."""
    control_action = state.get("control_system_action")
    plan = state.get("proposed_intervention") or {}
    if control_action:
        action_taken, action_source = str(control_action), "control_system"
    else:
        action_taken = plan.get("action") or state.get("action_taken")
        action_source = state.get("action_source") or "pulsegrid_plan"

    report = build_report(
        domain=state.get("resolved_domain") or "energy_grid",
        before_telemetry=state.get("telemetry_data") or {},
        after_telemetry=state.get("post_action_telemetry"),
        breached_metrics=state.get("breached_metrics"),
        action_taken=action_taken,
        action_source=action_source,
        approval_status=_approval_from_state(state),
        data_label=state.get("data_label") or "simulated",
        incident_id=state.get("incident_id"),
        diagnosis=state.get("root_cause"),
    )
    await enrich_with_llm(report)
    outcome_id = save_report(report, intervention_id=state.get("intervention_id"))
    report["outcome_id"] = outcome_id
    msg = (f"[VERIFY] [{report['outcome_status'].upper()}] {report['outcome_reason']} | "
           f"attribution: {report['attribution']} | data: {report['data_label']}")
    return {"intervention_report": report, "intervention_outcome_status": report["outcome_status"],
            "messages": [msg]}


evaluate_node = intervention_evaluation_node


def compute_display_state(report: Optional[Dict[str, Any]]) -> str:
    """Map an Agent 04 verify report to dashboard display_state: handled | watch | act_now."""
    if not isinstance(report, dict):
        return "handled"
    approval = str(report.get("approval_status") or "").lower()
    if approval == "rejected":
        return "rejected"
    status = str(report.get("outcome_status") or "").lower()
    if status == "resolved":
        ev = report.get("evidence") or {}
        if ev.get("new_breaches") or report.get("secondary_effects"):
            return "watch"
        return "handled"
    if status == "partially_resolved":
        return "watch"
    if status == "unresolved":
        return "act_now"
    # unverified / fallback
    risk = str(report.get("risk_level") or "").lower()
    if approval == "pending_approval" or (risk == "high" and approval != "approved"):
        return "act_now"
    return "unchecked"


__all__ = [
    "AGENT_NAME", "AGENT_CODE", "OUTCOME_STATUSES", "build_report", "enrich_with_llm", "save_report",
    "get_report", "list_reports", "record_operator_feedback", "init_outcomes_table",
    "simulate_post_action", "make_demo_telemetry", "intervention_evaluation_node", "evaluate_node",
    "compute_display_state",
]
