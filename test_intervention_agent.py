"""Verification suite for Agent 04: VERIFY (intervention_agent.py)."""

import os
import sys
import tempfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_tmp = tempfile.mkdtemp()
os.environ["PULSEGRID_DB"] = str(Path(_tmp) / "test_verify.db")
os.environ["PULSEGRID_DISABLE_LLM"] = "1"
os.environ["PULSEGRID_SCORE_SIMULATED"] = "1"

from db_memory import get_connection, init_db  # noqa: E402
from intervention_agent import (  # noqa: E402
    build_report,
    get_report,
    list_reports,
    make_demo_telemetry,
    record_operator_feedback,
    save_report,
)


def test_1_full_resolution():
    before, after = make_demo_telemetry("energy_grid", "resolved")
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=after,
                       action_taken="Switch Capacitor Bank 4")
    assert rep["outcome_status"] == "resolved", rep["outcome_status"]
    assert rep["evidence"]["metrics"][0]["recovery_pct"] == 100.0
    assert any("next 10 readings" in f["action"] for f in rep["recommended_follow_up"])
    print("1. Full Resolution -> PASS")


def test_2_partial_resolution():
    before, after = make_demo_telemetry("energy_grid", "partial")
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=after,
                       action_taken="Switch Capacitor Bank 4")
    assert rep["outcome_status"] == "partially_resolved", rep["outcome_status"]
    rec = rep["evidence"]["metrics"][0]["recovery_pct"]
    assert 45.0 <= rec <= 55.0, rec
    assert rep["remaining_risks"], "expected remaining risks"
    print(f"2. Partial Resolution (recovery={rec}%) -> PASS")


def test_3_unresolved_worsened():
    before, after = make_demo_telemetry("energy_grid", "worsened")
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=after,
                       action_taken="Switch Capacitor Bank 4")
    assert rep["outcome_status"] == "unresolved", rep["outcome_status"]
    assert rep["evidence"]["metrics"][0]["worsened"] is True
    assert any(f["requires_approval"] and "Escalate" in f["action"] for f in rep["recommended_follow_up"])
    print("3. Unresolved / Worsened -> PASS")


def test_4_missing_post_telemetry():
    before, _ = make_demo_telemetry("energy_grid", "resolved")
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=None,
                       action_taken="Switch Capacitor Bank 4")
    assert rep["outcome_status"] == "unverified", rep["outcome_status"]
    assert "no post-action telemetry supplied" in rep["outcome_reason"]
    print("4. Missing Post-Telemetry -> PASS")


def test_5_side_effect_breach():
    before, after = make_demo_telemetry("energy_grid", "resolved", metric="voltage_kv")
    # Introduce a new breach on temperature_c
    after["metrics"]["temperature_c"] = 88.0
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=after,
                       breached_metrics=["voltage_kv"], action_taken="Switch Capacitor Bank 4")
    assert rep["outcome_status"] == "partially_resolved", rep["outcome_status"]
    assert any(s["metric"] == "temperature_c" for s in rep["secondary_effects"])
    print("5. Side-Effect Breach -> PASS")


def test_6_precedent_score_update():
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT id, outcome_score FROM intervention_memory WHERE outcome_score >= 0.7 LIMIT 1").fetchone()
        iid, base_score = int(row["id"]), float(row["outcome_score"])
    before, after = make_demo_telemetry("energy_grid", "resolved")
    rep = build_report(domain="energy_grid", before_telemetry=before, after_telemetry=after,
                       action_taken="Switch Capacitor Bank 4", data_label="measured")
    oid = save_report(rep, intervention_id=iid)
    after_save = get_report(oid)
    expected_1 = round(min(1.0, base_score + 0.04), 3)
    assert after_save["score_after"] == expected_1, (base_score, after_save["score_after"])
    after_fb = record_operator_feedback(oid, "helped")
    expected_2 = round(min(1.0, base_score + 0.05), 3)
    assert after_fb["score_after"] == expected_2, (base_score, after_fb["score_after"])
    assert len(list_reports(domain="energy_grid", limit=5)) >= 1
    print(f"6. Precedent Score Update ({base_score} -> {expected_1} -> {expected_2}) -> PASS")


if __name__ == "__main__":
    test_1_full_resolution()
    test_2_partial_resolution()
    test_3_unresolved_worsened()
    test_4_missing_post_telemetry()
    test_5_side_effect_breach()
    test_6_precedent_score_update()
    print("\nALL 6 INTERVENTION AGENT TESTS PASSED!")
