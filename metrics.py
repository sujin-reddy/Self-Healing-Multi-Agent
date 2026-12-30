"""Pipeline metrics & decision audit log for PulseGrid AI.

One row per pipeline run in `pipeline_events` (same SQLite file as the
intervention memory). Records what happened (detection, risk, decision) and
how fast, so the dashboard — and the paper — can report real numbers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from db_memory import get_connection

_TS_FMT = "%Y-%m-%d %H:%M:%S.%f"


def init_metrics_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                domain TEXT,
                device_id TEXT,
                anomaly_detected INTEGER,
                ground_truth INTEGER,          -- 1/0 when the simulator knows, else NULL
                anomaly_type TEXT,
                risk_level TEXT,
                status TEXT,
                decision TEXT,                 -- none | auto_executed | pending | approved | rejected
                decided_at TEXT,
                pipeline_latency_ms REAL,
                diagnosis_source TEXT,         -- llm | fallback | ''
                plan_source TEXT               -- llm | precedent | default | ''
            );
            """
        )
        conn.commit()


def log_pipeline_run(result: Dict[str, Any], latency_ms: float, ground_truth: Optional[bool] = None) -> int:
    """Record one pipeline run; returns the event id (also stored on the result as `event_id`)."""
    init_metrics_db()
    anomaly = bool(result.get("anomaly_detected"))
    status = result.get("status", "")
    if not anomaly:
        decision = "none"
    elif status == "pending_approval":
        decision = "pending"
    else:
        decision = "auto_executed"
    telemetry = result.get("telemetry_data") or {}
    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO pipeline_events
            (created_at, domain, device_id, anomaly_detected, ground_truth, anomaly_type, risk_level,
             status, decision, pipeline_latency_ms, diagnosis_source, plan_source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime(_TS_FMT),
                result.get("resolved_domain", ""),
                str(telemetry.get("device_id", telemetry.get("substation_id", ""))),
                int(anomaly),
                None if ground_truth is None else int(bool(ground_truth)),
                result.get("detected_anomaly_type", ""),
                result.get("detected_risk_level", ""),
                status,
                decision,
                float(latency_ms),
                result.get("diagnosis_source", ""),
                result.get("plan_source", ""),
            ),
        )
        conn.commit()
        return cur.lastrowid or 0


def log_decision(event_id: Optional[int], decision: str) -> None:
    """Operator decision on a pending high-risk action ('approved' | 'rejected')."""
    if not event_id or decision not in ("approved", "rejected"):
        return
    init_metrics_db()
    with get_connection() as conn:
        conn.execute(
            "UPDATE pipeline_events SET decision = ?, decided_at = ?, status = ? "
            "WHERE id = ? AND decision = 'pending'",
            (decision, datetime.now().strftime(_TS_FMT), "complete" if decision == "approved" else "rejected", event_id),
        )
        conn.commit()


def get_domain_summary() -> List[Dict[str, Any]]:
    """Per-domain aggregates, plus an 'ALL' row."""
    init_metrics_db()
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM pipeline_events").fetchall()]

    def summarize(name: str, evs: List[Dict[str, Any]]) -> Dict[str, Any]:
        anomalies = [e for e in evs if e["anomaly_detected"]]
        lat = [e["pipeline_latency_ms"] for e in evs if e["pipeline_latency_ms"] is not None]
        decided = []
        for e in evs:
            if e["decision"] in ("approved", "rejected") and e["decided_at"]:
                try:
                    dt = datetime.strptime(e["decided_at"], _TS_FMT) - datetime.strptime(e["created_at"], _TS_FMT)
                    decided.append(dt.total_seconds())
                except ValueError:
                    pass
        labelled = [e for e in evs if e["ground_truth"] is not None]
        tp = sum(1 for e in labelled if e["ground_truth"] and e["anomaly_detected"])
        fp = sum(1 for e in labelled if not e["ground_truth"] and e["anomaly_detected"])
        fn = sum(1 for e in labelled if e["ground_truth"] and not e["anomaly_detected"])
        fallback = sum(1 for e in anomalies if e["diagnosis_source"] == "fallback")
        return {
            "domain": name,
            "readings": len(evs),
            "anomalies": len(anomalies),
            "auto_executed": sum(1 for e in evs if e["decision"] == "auto_executed"),
            "approved": sum(1 for e in evs if e["decision"] == "approved"),
            "rejected": sum(1 for e in evs if e["decision"] == "rejected"),
            "pending": sum(1 for e in evs if e["decision"] == "pending"),
            "avg_latency_ms": round(sum(lat) / len(lat), 1) if lat else None,
            "max_latency_ms": round(max(lat), 1) if lat else None,
            "avg_decision_s": round(sum(decided) / len(decided), 1) if decided else None,
            "llm_fallback_pct": round(100 * fallback / len(anomalies), 1) if anomalies else None,
            "precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
            "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
        }

    domains = sorted({e["domain"] for e in rows})
    out = [summarize(d, [e for e in rows if e["domain"] == d]) for d in domains]
    if rows:
        out.append(summarize("ALL", rows))
    return out


def get_recent_events(limit: int = 50) -> List[Dict[str, Any]]:
    init_metrics_db()
    with get_connection() as conn:
        cur = conn.execute(
            "SELECT id, created_at, domain, device_id, anomaly_type, risk_level, decision, "
            "pipeline_latency_ms, diagnosis_source, plan_source FROM pipeline_events ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]


def clear_metrics() -> None:
    init_metrics_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM pipeline_events")
        conn.commit()


__all__ = [
    "init_metrics_db", "log_pipeline_run", "log_decision",
    "get_domain_summary", "get_recent_events", "clear_metrics",
]
