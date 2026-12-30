"""Unit tests for the v2 simulated reflex layer (reflex.py)."""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from reflex import evaluate_reflex


def test_reflex_off_by_default():
    os.environ.pop("PULSEGRID_REFLEX", None)
    assert evaluate_reflex("seismic_gas", {"pga_g": 0.31}) is None


def test_reflex_fires_for_pga_031():
    os.environ["PULSEGRID_REFLEX"] = "on"
    try:
        res = evaluate_reflex("seismic_gas", {"pga_g": 0.31})
        assert res is not None
        assert "Close gas main valve (SIMULATED)" in res["reflex_action"]
        assert res["decision"] == "reflex_executed"
        assert res["reflex_time_ms"] >= 0.0
    finally:
        os.environ.pop("PULSEGRID_REFLEX", None)


def test_reflex_does_not_fire_for_pga_001():
    os.environ["PULSEGRID_REFLEX"] = "on"
    try:
        assert evaluate_reflex("seismic_gas", {"pga_g": 0.01}) is None
    finally:
        os.environ.pop("PULSEGRID_REFLEX", None)


def test_reflex_not_defined_for_dam_gates():
    os.environ["PULSEGRID_REFLEX"] = "on"
    try:
        assert evaluate_reflex("dam_flood", {"reservoir_level_m": 100.0, "inflow_m3s": 1800.0}) is None
        res = evaluate_reflex("dam_flood", {"downstream_level_m": 8.5})
        assert res is not None and "warning siren (SIMULATED)" in res["reflex_action"]
    finally:
        os.environ.pop("PULSEGRID_REFLEX", None)


if __name__ == "__main__":
    test_reflex_off_by_default()
    test_reflex_fires_for_pga_031()
    test_reflex_does_not_fire_for_pga_001()
    test_reflex_not_defined_for_dam_gates()
    print("ALL REFLEX TESTS PASSED")
