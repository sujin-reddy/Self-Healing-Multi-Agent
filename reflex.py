"""Fast, deterministic reflex layer (SIMULATED) for HGAP / PulseGrid v2.

Enabled ONLY when PULSEGRID_REFLEX=on. Evaluates pre-approved reflex_rules
from domain_config.py in milliseconds before the LLM is called.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from domain_config import get_domain_config


def is_reflex_enabled() -> bool:
    return os.environ.get("PULSEGRID_REFLEX", "").strip().lower() == "on"


def evaluate_reflex(domain_id: str, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Evaluate pre-approved reflex rules for `domain_id` against `metrics`.

    Returns None if PULSEGRID_REFLEX != 'on' or no rule triggers.
    Otherwise returns {"reflex_action": str, "reflex_time_ms": float, "decision": "reflex_executed"}.
    """
    if not is_reflex_enabled():
        return None

    t0 = time.perf_counter()
    cfg = get_domain_config(domain_id)
    rules = getattr(cfg, "reflex_rules", None) or {}
    if not rules:
        return None

    triggered_actions = []
    for metric_name, rule in rules.items():
        if metric_name not in metrics:
            continue
        try:
            val = float(metrics[metric_name])
        except (TypeError, ValueError):
            continue
        op = rule.get("op", ">")
        limit = float(rule.get("value", 0.0))
        hit = (op == ">" and val > limit) or (op == "<" and val < limit)
        if hit:
            action = str(rule.get("action", "")).strip()
            if action:
                if "SIMULATED" not in action.upper():
                    action = f"{action} (SIMULATED)"
                triggered_actions.append(action)

    if not triggered_actions:
        return None

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "reflex_action": "; ".join(triggered_actions),
        "reflex_time_ms": elapsed_ms,
        "decision": "reflex_executed",
    }


__all__ = ["is_reflex_enabled", "evaluate_reflex"]
