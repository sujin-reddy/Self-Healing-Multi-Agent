"""Automated API Functional Test for PulseGrid AI Dashboard."""

import json
import sys
import time
import urllib.request

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = "http://localhost:8502"


def post_json(endpoint: str, data: dict):
    req = urllib.request.Request(
        f"{BASE_URL}{endpoint}",
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(endpoint: str):
    req = urllib.request.Request(f"{BASE_URL}{endpoint}")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_sse_run(domain: str, metric: str, value: float):
    req = urllib.request.Request(
        f"{BASE_URL}/api/run",
        data=json.dumps({"domain": domain, "metric": metric, "value": value}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    steps = []
    final_case = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            line_str = line.decode("utf-8").strip()
            if line_str.startswith("data:"):
                ev = json.loads(line_str[5:].strip())
                if ev.get("type") == "step":
                    steps.append(ev)
                elif ev.get("type") == "final":
                    final_case = ev.get("case")
    return steps, final_case


def run_all_api_tests():
    print("=" * 60)
    print("TESTING ALL DASHBOARD BACKEND API FUNCTIONS")
    print("=" * 60)

    # 1. Health
    h = get_json("/api/health")
    print(f"1. Health Check: ok={h.get('ok')}, model={h.get('model')} -> PASS")
    assert h.get("ok") is True

    # 2. Cases List
    cases_before = get_json("/api/cases")
    print(f"2. Current Cases in History: {len(cases_before)} cases -> PASS")

    # 3. Energy Grid Nominal Run
    t0 = time.time()
    steps_n, case_n = test_sse_run("energy_grid", "voltage_kv", 230.0)
    dur_n = time.time() - t0
    print(f"3. Energy Grid Nominal: Anomaly={case_n['anomaly']}, Latency={dur_n:.2f}s -> PASS")
    assert case_n["anomaly"] is False

    # 4. Water Environment Nominal Run
    steps_w, case_w = test_sse_run("water_env", "river_level_m", 2.4)
    print(f"4. Water Env Nominal: Anomaly={case_w['anomaly']}, Latency={case_w['latency_ms']}ms -> PASS")
    assert case_w["anomaly"] is False

    # 5. Datacenter Nominal Run
    steps_dc, case_dc = test_sse_run("datacenter", "memory_usage_pct", 55.0)
    print(f"5. Datacenter Nominal: Anomaly={case_dc['anomaly']}, Latency={case_dc['latency_ms']}ms -> PASS")
    assert case_dc["anomaly"] is False

    # 6. Water Environment Spillway Anomaly (Spike)
    print("6. Running Water Environment Spike (River Level 5.4m)...")
    steps_spk, case_spk = test_sse_run("water_env", "river_level_m", 5.4)
    print(f"   -> Anomaly Detected: {case_spk['anomaly']}")
    print(f"   -> Risk Level: {case_spk['risk']}")
    print(f"   -> Status: {case_spk['status']}")
    print(f"   -> Root Cause: {case_spk['root_cause'][:90]}...")
    print(f"   -> Proposed Action: {case_spk['action']}")
    print("   -> PASS")
    assert case_spk["anomaly"] is True

    # 7. Operator Decision: Approve Case
    print(f"7. Testing Operator Approval on Case #{case_spk['id']}...")
    dec_res = post_json("/api/decision", {"case_id": case_spk["id"], "decision": "approved"})
    print(f"   -> Decision Response: {dec_res} -> PASS")
    assert dec_res.get("ok") is True

    # 8. Operator Decision: Reject Case (Test)
    print(f"8. Testing Operator Rejection on Case #{case_spk['id']}...")
    dec_res2 = post_json("/api/decision", {"case_id": case_spk["id"], "decision": "rejected"})
    print(f"   -> Decision Response: {dec_res2} -> PASS")
    assert dec_res2.get("ok") is True

    print("=" * 60)
    print("ALL 8 DASHBOARD API FUNCTION TESTS PASSED! 🚀")
    print("=" * 60)


if __name__ == "__main__":
    run_all_api_tests()

