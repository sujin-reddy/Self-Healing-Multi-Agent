"""Real-data replay: feed rows of a CSV through the same pipeline as simulated telemetry.

CSV format: one row per reading; columns matching a domain's metric names
(e.g. river_level_m, flow_rate_m3s). Optional device-id column. Units must match
domain_config.py (thresholds are in those units).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from domain_config import get_domain_config

NO_COLUMN = "(none)"


def auto_column_map(columns: List[str], domain_id: str) -> Dict[str, str]:
    """Map each domain metric to a CSV column of the same name (case-insensitive), else NO_COLUMN."""
    lowered = {c.lower().strip(): c for c in columns}
    cfg = get_domain_config(domain_id)
    return {m: lowered.get(m.lower(), NO_COLUMN) for m in cfg.metric_thresholds}


def row_to_telemetry(
    row: pd.Series,
    domain_id: str,
    column_map: Dict[str, str],
    device_col: Optional[str] = None,
    row_index: int = 0,
) -> Optional[Dict[str, Any]]:
    """Convert one CSV row to a telemetry payload; None if no usable metric values."""
    metrics: Dict[str, float] = {}
    for metric, col in column_map.items():
        if col == NO_COLUMN or col not in row.index:
            continue
        try:
            val = float(row[col])
        except (TypeError, ValueError):
            continue
        if math.isnan(val):
            continue
        metrics[metric] = val
    if not metrics:
        return None
    device = str(row[device_col]) if device_col and device_col in row.index else f"CSV-ROW-{row_index + 1:05d}"
    return {"domain": domain_id, "device_id": device, "metrics": metrics}


def iter_telemetry(
    df: pd.DataFrame,
    domain_id: str,
    column_map: Optional[Dict[str, str]] = None,
    device_col: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield telemetry payloads for every usable row."""
    column_map = column_map or auto_column_map(list(df.columns), domain_id)
    for i, (_, row) in enumerate(df.iterrows()):
        payload = row_to_telemetry(row, domain_id, column_map, device_col, i)
        if payload is not None:
            yield payload


__all__ = ["NO_COLUMN", "auto_column_map", "row_to_telemetry", "iter_telemetry"]
