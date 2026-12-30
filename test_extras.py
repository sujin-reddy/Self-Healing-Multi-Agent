"""Tests for the simulator, CSV replay, operator decisions, metrics and the experiment runner.

Run:  python test_extras.py      (uses an isolated temp database, no LLM required)
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Windows consoles default to cp1252 and crash on the emoji below.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_tmp = tempfile.mkdtemp()
os.environ["PULSEGRID_DB"] = str(Path(_tmp) / "test.db")
os.environ["PULSEGRID_DISABLE_LLM"] = "1"

import pandas as pd  # noqa: E402

import metrics  # noqa: E402
from db_memory import get_past_interventions, init_db  # noqa: E402
from domain_config import DOMAIN_REGISTRY  # noqa: E402
from main import run_pipeline  # noqa: E402
from operator_actions import resolve_pending  # noqa: E402
from replay import NO_COLUMN, auto_column_map, iter_telemetry  # noqa: E402
from simulator import generate_domain_telemetry  # noqa: E402

ROOT = Path(__file__).parent


def test_simulator_ranges_cross_thresholds():
    for domain_id, cfg in DOMAIN_REGISTRY.items():
        nominal = generate_domain_telemetry(domain_id, spike=False)["metrics"]
        spike = generate_domain_telemetry(domain_id, spike=True)["metrics"]
        for m, rule in cfg.metric_thresholds.items():
            breach = (lambda v: v > rule["value"]) if rule["op"] == ">" else (lambda v: v < rule["value"])
            assert not breach(nominal[m]), f"{domain_id}.{m} nominal breaches threshold"
            assert breach(spike[m]), f"{domain_id}.{m} spike does not breach threshold"
    single = generate_domain_telemetry("datacenter", spike=True, spike_metrics=["memory_usage_pct"])["metrics"]
    assert single["memory_usage_pct"] > 92 and single["gpu_temp_c"] < 85
    print("✅ simulator: nominal/spike/single-metric ranges correct")


def test_replay_mapping_and_rows():
    df = pd.DataFrame({"River_Level_M": [2.0, 5.2, None], "flow_rate_m3s": [100, 400, "bad"], "junk": [1, 2, 3]})
    cmap = auto_column_map(list(df.columns), "water_env")
    assert cmap["river_level_m"] == "River_Level_M" and cmap["turbidity_ntu"] == NO_COLUMN
    rows = list(iter_telemetry(df, "water_env", cmap))
    # row 3 has no usable value in any mapped column -> skipped
    assert len(rows) == 2, len(rows)
    partial = list(iter_telemetry(pd.DataFrame({"river_level_m": [None], "flow_rate_m3s": [400]}), "water_env"))
    assert partial[0]["metrics"] == {"flow_rate_m3s": 400.0}, "partial rows keep their valid metrics"
    empty = list(iter_telemetry(pd.DataFrame({"x": [1]}), "water_env"))
    assert empty == [], "rows with no usable metrics must be skipped"
    print("✅ replay: column mapping, NaN/bad-value handling, empty-row skip")


def test_operator_decisions_and_metrics():
    init_db()
    res = run_pipeline(generate_domain_telemetry("water_env", spike=True), ground_truth=True)
    assert res["status"] == "pending_approval" and res.get("event_id")
    rejected = resolve_pending(res, "rejected")
    assert rejected["status"] == "rejected"
    assert all(not r["action_taken"].startswith("[REJECTED]")
               for r in get_past_interventions(res["detected_anomaly_type"], limit=10, domain="water_env"))
    res2 = run_pipeline(generate_domain_telemetry("water_env", spike=True), ground_truth=True)
    assert resolve_pending(res2, "approved")["status"] == "complete"
    summ = {r["domain"]: r for r in metrics.get_domain_summary()}
    assert summ["water_env"]["rejected"] == 1 and summ["water_env"]["approved"] == 1
    assert summ["water_env"]["precision"] == 1.0
    print("✅ operator: approve/reject saved correctly, rejection excluded from precedents, metrics counted")


def test_prompt_grounding():
    """The LLM prompts must name the breached limits and say everything else is normal."""
    import asyncio

    import nodes

    seen = []

    class _Resp:
        def __init__(self, content):
            self.content = content

    class _FakeLLM:
        async def ainvoke(self, messages):
            text = messages[-1].content
            seen.append(text)
            return _Resp('{"action": "A", "cost": 1.0, "expected_impact": "B"}' if "Return ONLY valid JSON" in text else "diag")

    original = nodes._get_llm
    old_iv_llm = os.environ.get("PULSEGRID_INTERVENTION_LLM")
    os.environ["PULSEGRID_INTERVENTION_LLM"] = "0"
    nodes._get_llm = lambda model_name=None: _FakeLLM()
    try:
        tel = {"domain": "energy_grid", "device_id": "T-1",
               "metrics": {"voltage_kv": 230.1, "temperature_c": 51.47, "frequency_hz": 60.0, "load_mw": 132.5, "power_factor": 0.84}}
        res = run_pipeline(tel)
        assert res["breached_metrics"] == ["power_factor"], res["breached_metrics"]
        assert len(seen) == 2 and all("Limits breached" in p and "Reactive deficit PF" in p for p in seen)
        assert all("NOT part of the cause" in p for p in seen)
        seen.clear()
        nominal = run_pipeline({"domain": "energy_grid", "device_id": "T-2", "metrics": {"voltage_kv": 230.0, "power_factor": 0.97}})
        assert not nominal["anomaly_detected"] and not seen and not nominal["breached_metrics"]
    finally:
        nodes._get_llm = original
        if old_iv_llm is None:
            os.environ.pop("PULSEGRID_INTERVENTION_LLM", None)
        else:
            os.environ["PULSEGRID_INTERVENTION_LLM"] = old_iv_llm
    print("✅ prompts: breached limits named, nominal readings never reach the LLM")


def test_experiment_runner_outputs():
    out = Path(_tmp) / "exp"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "run_experiment.py"), "--n", "2", "--no-llm", "--out", str(out)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    for f in ("events.csv", "summary_by_scenario.csv", "summary_by_domain.csv", "summary_latency_by_source.csv", "config.json"):
        assert (out / f).exists(), f"missing {f}"
    ev = pd.read_csv(out / "events.csv")
    assert {"root_cause", "proposed_action", "breached_metrics", "telemetry"} <= set(ev.columns), "events.csv columns missing"
    assert json.load(open(out / "config.json"))["prompt_version"] == "v2-grounded"
    inj = ev[ev["scenario"].str.startswith("single:")]
    assert all(r.scenario.split(":")[1] in r.breached_metrics.split(";") for r in inj.itertuples()), "single-metric spike must be the breached metric"
    assert set(ev["domain"]) == set(DOMAIN_REGISTRY)
    nominal = ev[ev["scenario"] == "nominal"]
    assert not nominal["detected"].any(), "nominal readings must not trigger anomalies"
    assert ev[ev["scenario"] != "nominal"]["detected"].all(), "every injected anomaly must be detected"
    print("✅ experiment runner: outputs written, nominal clean, all injected anomalies detected")


if __name__ == "__main__":
    test_simulator_ranges_cross_thresholds()
    test_replay_mapping_and_rows()
    test_operator_decisions_and_metrics()
    test_prompt_grounding()
    test_experiment_runner_outputs()
    print("\nALL EXTRA TESTS PASSED 🚀")
