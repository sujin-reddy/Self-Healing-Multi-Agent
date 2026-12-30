"""Telemetry simulator — generates nominal / anomalous readings for any registered domain."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from domain_config import get_domain_config, get_sim_range


def generate_domain_telemetry(
    domain_id: str,
    spike: bool = False,
    spike_metrics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generate a reading for ANY registered domain.

    spike=False  -> all metrics nominal
    spike=True   -> every metric spikes (compound), or only `spike_metrics` if given
    Ranges come from domain_config.py, so new domains need no changes here.
    """
    domain_cfg = get_domain_config(domain_id)
    metrics: Dict[str, float] = {}
    for metric_name, rule in domain_cfg.metric_thresholds.items():
        metric_spike = spike and (spike_metrics is None or metric_name in spike_metrics)
        low, high = get_sim_range(rule, spike=metric_spike)
        metrics[metric_name] = round(random.uniform(low, high), 2)

    device_id = f"{random.choice(domain_cfg.device_id_prefixes)}-{random.randint(1, 12):02d}"
    return {"domain": domain_id, "device_id": device_id, "metrics": metrics}


__all__ = ["generate_domain_telemetry"]
