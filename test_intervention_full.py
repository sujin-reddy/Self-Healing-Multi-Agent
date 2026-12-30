"""test_intervention_full.py - 20 checks for Agent 04: VERIFY.

Run:  python test_intervention_full.py        (or: pytest test_intervention_full.py -q)
Uses a temporary database. Your real interventions.db is never touched.
No LLM is used (PULSEGRID_DISABLE_LLM=1 is set here).
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path

os.environ["PULSEGRID_DISABLE_LLM"] = "1"
os.environ.pop("PULSEGRID_SCORE_SIMULATED", None)

import db_memory  # noqa: E402
import intervention_agent as ia  # noqa: E402
from domain_config import DOMAIN_REGISTRY  # noqa: E402


def fresh_db() -> None:
    d = tempfile.mkdtemp()
    db_memory.DB_PATH = Path(d) / "test.db"
    db_memory.init_db()
    ia.init_outcomes_table()
    os.environ.pop("PULSEGRID_SCORE_SIMULATED", None)


def grid_before(**over):
    m = {"voltage_kv": 212.4, "temperature_c": 50.0, "frequency_hz": 60.0, "load_mw": 120.0, "power_factor": 0.95}
    m.update(over)
    return {"device_id": "SUB-EAST-07", "domain": "energy_grid", "metrics": m}


def rep(before, after, **kw):
    kw.setdefault("domain", "energy_grid")
    return ia.build_report(before_telemetry=before, after_telemetry=after, action_taken="Switch capacitor bank 4", **kw)


# ---- status logic -----------------------------------------------------
def test_01_resolved():
    b = grid_before()
    r = rep(b, grid_before(voltage_kv=229.0))
    assert r["outcome_status"] == "resolved", r["outcome_reason"]
    assert r["pulsegrid_credit"] == "possible"


def test_02_partial_single_metric():
    b = grid_before(voltage_kv=230.0, temperature_c=90.0)
    a = grid_before(voltage_kv=230.0, temperature_c=85.0)  # 50% of the way to 80
    r = rep(b, a)
    m = r["evidence"]["metrics"][0]
    assert r["outcome_status"] == "partially_resolved" and m["recovery_pct"] == 50.0


def test_03_unresolved_unchanged():
    r = rep(grid_before(), grid_before(voltage_kv=212.5))
    assert r["outcome_status"] == "unresolved" and r["pulsegrid_credit"] == "none"


def test_04_worsened():
    r = rep(grid_before(), grid_before(voltage_kv=205.0))
    m = r["evidence"]["metrics"][0]
    assert r["outcome_status"] == "unresolved" and m["worsened"] is True
    assert any("getting worse" in x for x in r["remaining_risks"])


def test_05_no_after_data_is_unverified():
    r = rep(grid_before(), None)
    assert r["outcome_status"] == "unverified"
    assert any("post-action" in f["action"] for f in r["recommended_follow_up"])


def test_06_missing_metric_never_resolved():
    b = grid_before(voltage_kv=212.0, temperature_c=90.0)
    a = {"device_id": "x", "metrics": {"voltage_kv": 229.0}}  # temperature missing
    r = rep(b, a)
    assert r["outcome_status"] == "partially_resolved", r["outcome_status"]
    assert any(m["status"] == "unverified" for m in r["evidence"]["metrics"])


def test_07_pending_approval_unverified():
    r = rep(grid_before(), grid_before(voltage_kv=229.0), approval_status="pending_approval")
    assert r["outcome_status"] == "unverified" and r["attribution"] == "awaiting_approval"


def test_08_rejected_not_executed():
    r = rep(grid_before(), grid_before(voltage_kv=229.0), approval_status="rejected")
    assert r["attribution"] == "not_executed" and r["pulsegrid_credit"] == "none"


def test_09_control_system_gets_no_credit():
    r = rep(grid_before(), grid_before(voltage_kv=229.0), action_source="control_system", approval_status="not_applicable")
    assert r["outcome_status"] == "resolved" and r["attribution"] == "control_system" and r["pulsegrid_credit"] == "none"


def test_10_no_action_recorded():
    r = ia.build_report(domain="energy_grid", before_telemetry=grid_before(),
                        after_telemetry=grid_before(voltage_kv=229.0), action_taken=None)
    assert r["attribution"] == "no_action_recorded" and r["pulsegrid_credit"] == "none"


def test_11_side_effect_downgrades_resolved():
    b = grid_before()
    a = grid_before(voltage_kv=229.0, temperature_c=85.0)  # new breach
    r = rep(b, a)
    assert r["outcome_status"] == "partially_resolved"
    assert r["secondary_effects"] and r["secondary_effects"][0]["metric"] == "temperature_c"


def test_12_near_threshold_flagged():
    r = rep(grid_before(), grid_before(voltage_kv=219.0))  # inside 218.5 but barely
    assert r["outcome_status"] == "resolved"
    assert any("close to its limit" in x for x in r["remaining_risks"])


def test_13_overshoot_to_opposite_limit():
    r = rep(grid_before(), grid_before(voltage_kv=245.0))  # sag fixed, now surge
    assert r["outcome_status"] == "unresolved"


def test_14_mixed_two_metrics():
    b = grid_before(voltage_kv=212.0, temperature_c=90.0)
    a = grid_before(voltage_kv=229.0, temperature_c=90.0)
    r = rep(b, a)
    assert r["outcome_status"] == "partially_resolved"


def test_15_all_domains_all_outcomes():
    expect = {"resolved": "resolved", "partial": "partially_resolved", "unresolved": "unresolved", "worsened": "unresolved"}
    for dom, cfg in DOMAIN_REGISTRY.items():
        for metric in cfg.metric_thresholds:
            for out, want in expect.items():
                before, after = ia.make_demo_telemetry(dom, out, metric)
                r = ia.build_report(domain=dom, before_telemetry=before, after_telemetry=after,
                                    action_taken="demo action")
                assert r["outcome_status"] == want, f"{dom}/{metric}/{out} -> {r['outcome_status']}"


def test_16_llm_off_uses_fallback_and_keeps_status():
    r = rep(grid_before(), grid_before(voltage_kv=229.0))
    status = r["outcome_status"]
    asyncio.run(ia.enrich_with_llm(r))
    assert r["explanation_source"] == "fallback" and r["outcome_status"] == status and r["explanation"]


def test_17_followups_never_executed():
    r = rep(grid_before(), grid_before(voltage_kv=212.5))
    assert r["recommended_follow_up"]
    assert all(f["executed"] is False for f in r["recommended_follow_up"])
    assert any(f["requires_approval"] for f in r["recommended_follow_up"])


# ---- database + scoring ---------------------------------------------
def _link_precedent(score=0.95):
    return db_memory.save_intervention("voltage_sag", "Switch capacitor bank 4", score, domain="energy_grid")


def test_18_db_roundtrip_and_upsert():
    fresh_db()
    n_before = len(db_memory.get_past_interventions("voltage_sag", limit=50))
    r = rep(grid_before(), None, approval_status="pending_approval", incident_id="inc1")
    oid = ia.save_report(r)
    r2 = rep(grid_before(), grid_before(voltage_kv=229.0), incident_id="inc1")
    oid2 = ia.save_report(r2)
    assert oid == oid2 and len(ia.list_reports()) == 1
    assert ia.get_report(oid)["outcome_status"] == "resolved"
    assert len(db_memory.get_past_interventions("voltage_sag", limit=50)) == n_before  # memory table untouched


def test_19_scoring_rules():
    fresh_db()
    # simulated data: outcome NOT applied by default
    pid = _link_precedent(0.95)
    ia.save_report(rep(grid_before(), grid_before(voltage_kv=229.0), incident_id="a"), intervention_id=pid)
    assert _score(pid) == 0.95
    # demo switch on: resolved raises, capped at 1.0
    os.environ["PULSEGRID_SCORE_SIMULATED"] = "1"
    pid2 = _link_precedent(0.95)
    ia.save_report(rep(grid_before(), grid_before(voltage_kv=229.0), incident_id="b"), intervention_id=pid2)
    assert abs(_score(pid2) - 0.99) < 1e-6
    # unresolved drops below 0.7 and leaves retrieval
    pid3 = _link_precedent(0.95)
    ia.save_report(rep(grid_before(), grid_before(voltage_kv=212.5), incident_id="c"), intervention_id=pid3)
    assert _score(pid3) < 0.7
    assert pid3 not in [p["id"] for p in db_memory.get_past_interventions("voltage_sag", limit=50)]
    # rejected precedent never adjusted
    pid4 = db_memory.save_intervention("voltage_sag", "[REJECTED] x", 0.2, domain="energy_grid")
    ia.save_report(rep(grid_before(), grid_before(voltage_kv=229.0), incident_id="d"), intervention_id=pid4)
    assert _score(pid4) == 0.2


def test_20_feedback_idempotent():
    fresh_db()
    pid = _link_precedent(0.95)
    oid = ia.save_report(rep(grid_before(), None, approval_status="approved", incident_id="f"), intervention_id=pid)
    ia.record_operator_feedback(oid, "did_not_help")
    s1 = _score(pid)
    ia.record_operator_feedback(oid, "did_not_help")
    assert _score(pid) == s1 and abs(s1 - 0.75) < 1e-6
    try:
        ia.record_operator_feedback(oid, "maybe")
        raise AssertionError("bad feedback should raise")
    except ValueError:
        pass


def _score(pid: int) -> float:
    with sqlite3.connect(str(db_memory.DB_PATH)) as c:
        return round(c.execute("SELECT outcome_score FROM intervention_memory WHERE id=?", (pid,)).fetchone()[0], 3)


def test_21_llm_3_calls_cannot_override_status():
    import nodes
    from main import app_graph, _initial_state

    fresh_db()
    calls = []

    class _Resp:
        def __init__(self, content):
            self.content = content

    class _FakeLLM:
        async def ainvoke(self, messages):
            text = messages[-1].content
            calls.append(text)
            if "Return ONLY valid JSON" in text:
                return _Resp('{"action": "Switch capacitor bank 4", "cost": 1.0, "expected_impact": "Restore voltage"}')
            if "Explain this incident outcome" in text:
                return _Resp("Everything is fully resolved and back to normal.")
            return _Resp("Undervoltage sag detected.")

    orig_get = nodes._get_llm
    old_iv = os.environ.pop("PULSEGRID_INTERVENTION_LLM", None)
    nodes._get_llm = lambda model_name=None: _FakeLLM()
    try:
        st = _initial_state(grid_before())
        st["post_action_telemetry"] = grid_before(voltage_kv=212.5)  # unresolved
        st["approval_status"] = "auto_executed"
        res = asyncio.run(app_graph.ainvoke(st))
        assert len(calls) == 3, f"Expected 3 LLM calls, got {len(calls)}"
        rep_out = res["intervention_report"]
        assert rep_out["outcome_status"] == "unresolved", rep_out["outcome_status"]
        assert rep_out["explanation_source"] == "llm", rep_out["explanation_source"]
    finally:
        nodes._get_llm = orig_get
        if old_iv is not None:
            os.environ["PULSEGRID_INTERVENTION_LLM"] = old_iv


def test_22_precedent_linking_and_score_note():
    from main import run_pipeline
    from operator_actions import resolve_pending

    fresh_db()
    # Low-risk auto-executed incident links intervention_id
    low_tel = grid_before(load_mw=170.0, voltage_kv=230.0)
    res_low = run_pipeline(low_tel, ground_truth=True)
    assert res_low.get("intervention_id"), "low-risk run must return intervention_id"
    rep_low = res_low["intervention_report"]
    assert "no linked precedent" not in (rep_low.get("score_note") or ""), rep_low.get("score_note")

    # High-risk rejected incident links rejected precedent and never adjusts it
    high_tel = grid_before(voltage_kv=212.0)
    res_high = run_pipeline(high_tel, ground_truth=True)
    res_rej = resolve_pending(res_high, "rejected")
    rep_rej = ia.get_report(res_rej["intervention_report"]["outcome_id"])
    assert rep_rej["score_note"] == "rejected precedent; never adjusted", rep_rej["score_note"]


def test_23_picker_off_unverified():
    from main import run_pipeline
    fresh_db()
    low_tel = grid_before(load_mw=170.0, voltage_kv=230.0)
    res = run_pipeline(low_tel, ground_truth=False)
    assert res["intervention_report"]["outcome_status"] == "unverified"


def test_24_low_risk_picker_outcomes():
    fresh_db()
    low_tel = grid_before(load_mw=170.0, voltage_kv=230.0)
    for outcome, expected in [("resolved", "resolved"), ("partial", "partially_resolved"), ("unresolved", "unresolved")]:
        after = ia.simulate_post_action(low_tel, "energy_grid", outcome)
        rep_out = ia.build_report(
            before_telemetry=low_tel,
            after_telemetry=after,
            action_taken="Balance grid load",
            domain="energy_grid",
            data_label="simulated",
            approval_status="auto_executed",
        )
        assert rep_out["outcome_status"] == expected, (outcome, rep_out["outcome_status"])
        assert rep_out["data_label"] == "simulated"


def test_25_high_risk_picker_timing():
    from main import run_pipeline
    from operator_actions import resolve_pending
    fresh_db()
    high_tel = grid_before(voltage_kv=212.0)
    res_pending = run_pipeline(high_tel, ground_truth=False)
    assert res_pending["intervention_report"]["outcome_status"] == "unverified"
    after = ia.simulate_post_action(high_tel, "energy_grid", "resolved")
    res_pending["post_action_telemetry"] = after
    res_app = resolve_pending(res_pending, "approved")
    assert res_app["intervention_report"]["outcome_status"] == "resolved"
    res_rej = resolve_pending(res_pending, "rejected")
    assert res_rej["intervention_report"]["attribution"] == "not_executed"


def test_26_display_state_mapping():
    assert ia.compute_display_state({"outcome_status": "resolved"}) == "handled"
    assert ia.compute_display_state({"outcome_status": "partially_resolved"}) == "watch"
    assert ia.compute_display_state({"outcome_status": "unresolved"}) == "act_now"
    assert ia.compute_display_state({"outcome_status": "unverified", "risk_level": "low"}) == "unchecked"
    assert ia.compute_display_state({"outcome_status": "unverified", "risk_level": "high"}) == "act_now"
    assert ia.compute_display_state({"outcome_status": "resolved", "evidence": {"new_breaches": ["temp_c"]}}) == "watch"


def test_27_api_decision_and_display_state():
    import json
    from fastapi.testclient import TestClient
    import pulsegrid_api

    fresh_db()
    client = TestClient(pulsegrid_api.app)

    def run_api(domain, metric, value, outcome="unverified"):
        resp = client.post("/api/run", json={"domain": domain, "metric": metric, "value": value, "outcome": outcome})
        assert resp.status_code == 200
        for line in resp.text.splitlines():
            if line.startswith("data: "):
                ev = json.loads(line[6:])
                if ev.get("type") == "final":
                    return ev["case"]
        raise AssertionError("No final SSE event")

    # Low-risk with each picker value
    for outcome, want_ds in [("resolved", "handled"), ("partial", "watch"), ("unresolved", "act_now"), ("unverified", "unchecked")]:
        c = run_api("datacenter", "memory_usage_pct", 95.0, outcome)
        assert c["display_state"] == want_ds, (outcome, c["display_state"], (c.get("intervention_report") or {}).get("outcome_status"))

    # High-risk + approve
    for outcome, want_status, want_ds in [
        ("resolved", "resolved", "handled"),
        ("partial", "partially_resolved", "watch"),
        ("unresolved", "unresolved", "act_now"),
        ("unverified", "unverified", "unchecked"),
    ]:
        c = run_api("water_env", "river_level_m", 5.4, outcome)
        d = client.post("/api/decision", json={"case_id": c["id"], "decision": "approved"}).json()
        assert d["ok"] is True
        assert d["intervention_report"]["outcome_status"] == want_status
        assert d["intervention_report"]["approval_status"] == "approved"
        assert d["display_state"] == want_ds, (outcome, d["display_state"])

    # High-risk + reject
    c_rej = run_api("water_env", "river_level_m", 5.4, "resolved")
    d_rej = client.post("/api/decision", json={"case_id": c_rej["id"], "decision": "rejected"}).json()
    assert d_rej["intervention_report"]["approval_status"] == "rejected"
    assert d_rej["intervention_report"]["attribution"] == "not_executed"
    assert d_rej["display_state"] == "rejected"

    # No-anomaly run
    c_norm = run_api("datacenter", "memory_usage_pct", 80.0, "unverified")
    assert c_norm["anomaly"] is False


def test_28_sse_stream_display_state():
    import json
    from fastapi.testclient import TestClient
    import pulsegrid_api

    fresh_db()
    client = TestClient(pulsegrid_api.app)
    for outcome, want_ds in [
        ("resolved", "handled"),
        ("partial", "watch"),
        ("unresolved", "act_now"),
        ("unverified", "unchecked"),
    ]:
        fin = None
        with client.stream(
            "POST",
            "/api/run",
            json={"domain": "datacenter", "metric": "memory_usage_pct", "value": 95.0, "outcome": outcome},
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev.get("type") == "final":
                        fin = ev["case"]
        assert fin is not None, outcome
        assert fin["display_state"] == want_ds, (outcome, fin["display_state"])


def test_29_dedup_precedent_followups():
    fresh_db()
    db_memory.save_intervention("voltage_sag", "Switch Capacitor Bank 4", 0.95, domain="energy_grid")
    db_memory.save_intervention("voltage_sag", "  switch capacitor bank 4  ", 0.92, domain="energy_grid")
    r = rep(grid_before(), grid_before(voltage_kv=212.5))
    prec_actions = [f["action"].strip().lower() for f in r["recommended_follow_up"] if f.get("source") == "precedent"]
    assert len(prec_actions) == len(set(prec_actions)), prec_actions


def main() -> int:
    fresh_db()
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
