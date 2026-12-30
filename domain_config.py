"""Domain configuration registry for PulseGrid AI multi-domain routing.

Each operating domain (energy_grid, datacenter, water_env, ...) defines its
own metric thresholds, routing aliases, and simulation ranges here. Adding a
new domain should require ONLY a new entry in DOMAIN_REGISTRY — no changes
to nodes.py, graph.py, or app.py.

Threshold rule shape (consumed by nodes.monitoring_node + app.py's simulator):
    {
        "value": float,               # primary threshold
        "op": ">" | "<",              # primary comparison
        "label": str,                 # human-readable violation name
        "unit": str,                  # display unit, "" if unitless
        "anomaly_type": str,          # category tag used for LLM prompt + memory lookup
        "risk_level": "low" | "high", # drives the Risk Gate — high pauses for human approval
        # optional secondary rule (e.g. undervoltage AND overvoltage on one metric)
        "secondary_op": ">" | "<",
        "secondary_value": float,
        "secondary_label": str,
        "secondary_anomaly_type": str,
        "secondary_risk_level": "low" | "high",
        # simulation ranges for app.py's telemetry generator — kept explicit
        # rather than derived from `value` because some metrics (e.g. AC
        # frequency) vary by a tiny absolute margin, not a % of threshold.
        "sim_nominal_range": [low, high],
        "sim_spike_range": [low, high],
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from pydantic import BaseModel, Field


class DomainClassification(BaseModel):
    """Structured output schema for LLM-fallback domain classification."""

    domain_id: str = Field(description="Best matching domain id from the candidate list provided in the prompt.")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score for this classification, 0.0-1.0.")


@dataclass
class DomainConfig:
    """Per-domain configuration: routing aliases, thresholds, and display metadata."""

    domain_id: str
    label: str
    device_label: str = "Device"
    device_id_prefixes: List[str] = field(default_factory=lambda: ["UNIT"])
    tag_aliases: List[str] = field(default_factory=list)
    metric_thresholds: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    reflex_rules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    diagnostic_persona: str = "You are a systems diagnostic expert."


def _sim_range(rule: Dict[str, Any], spike: bool) -> tuple[float, float]:
    """Return (low, high) for telemetry simulation.

    Uses the rule's explicit sim_nominal_range/sim_spike_range when present;
    otherwise derives a generic +/-20% band around the threshold as a safety
    net so a domain added without sim ranges still simulates something sane.
    """
    key = "sim_spike_range" if spike else "sim_nominal_range"
    if key in rule:
        return tuple(rule[key])  # type: ignore[return-value]

    threshold = float(rule.get("value", 1.0))
    op = rule.get("op", ">")
    if op == ">":
        return (threshold * 1.05, threshold * 1.25) if spike else (threshold * 0.45, threshold * 0.75)
    return (threshold * 0.90, threshold * 0.98) if spike else (threshold * 1.03, threshold * 1.10)


DOMAIN_REGISTRY: Dict[str, DomainConfig] = {
    "energy_grid": DomainConfig(
        domain_id="energy_grid",
        label="Energy Grid / Substation",
        device_label="Substation",
        device_id_prefixes=["SUB-NORTH", "SUB-SOUTH", "SUB-EAST", "SUB-WEST", "SUB-CENTRAL"],
        tag_aliases=["energy_grid", "substation", "grid", "voltage", "transformer", "feeder"],
        diagnostic_persona="You are a smart-grid diagnostic expert and power systems engineer.",
        metric_thresholds={
            "voltage_kv": {
                "value": 218.5, "op": "<", "label": "Undervoltage sag", "unit": "kV",
                "anomaly_type": "voltage_sag", "risk_level": "high",
                "secondary_op": ">", "secondary_value": 241.5, "secondary_label": "Overvoltage surge",
                "secondary_anomaly_type": "voltage_surge", "secondary_risk_level": "high",
                "sim_nominal_range": [225.0, 235.0], "sim_spike_range": [208.0, 216.0],
            },
            "temperature_c": {
                "value": 80.0, "op": ">", "label": "Core temperature alarm", "unit": "°C",
                "anomaly_type": "thermal_overload", "risk_level": "high",
                "sim_nominal_range": [38.0, 55.0], "sim_spike_range": [82.0, 92.0],
            },
            "frequency_hz": {
                "value": 59.80, "op": "<", "label": "Frequency decay", "unit": "Hz",
                "anomaly_type": "frequency_decay", "risk_level": "high",
                "sim_nominal_range": [59.92, 60.08], "sim_spike_range": [59.65, 59.78],
            },
            "load_mw": {
                "value": 165.0, "op": ">", "label": "Feeder capacity overload", "unit": "MW",
                "anomaly_type": "thermal_overload", "risk_level": "low",
                "sim_nominal_range": [90.0, 145.0], "sim_spike_range": [168.0, 178.0],
            },
            "power_factor": {
                "value": 0.90, "op": "<", "label": "Reactive deficit PF", "unit": "",
                "anomaly_type": "reactive_power_deficit", "risk_level": "low",
                "sim_nominal_range": [0.93, 0.98], "sim_spike_range": [0.78, 0.88],
            },
        },
    ),
    "datacenter": DomainConfig(
        domain_id="datacenter",
        label="Data Center / DevOps",
        device_label="Node",
        device_id_prefixes=["DC-RACK", "DC-NODE", "DC-GPU"],
        tag_aliases=["datacenter", "data_center", "server", "gpu", "rack", "cpu", "devops"],
        diagnostic_persona="You are a data center site reliability engineer specializing in thermal and compute infrastructure.",
        metric_thresholds={
            "gpu_temp_c": {
                "value": 85.0, "op": ">", "label": "GPU thermal limit exceeded", "unit": "°C",
                "anomaly_type": "gpu_thermal_overload", "risk_level": "high",
                "sim_nominal_range": [45.0, 65.0], "sim_spike_range": [88.0, 97.0],
            },
            "cpu_temp_c": {
                "value": 90.0, "op": ">", "label": "CPU thermal limit exceeded", "unit": "°C",
                "anomaly_type": "cpu_thermal_overload", "risk_level": "high",
                "sim_nominal_range": [40.0, 60.0], "sim_spike_range": [93.0, 102.0],
            },
            "memory_usage_pct": {
                "value": 92.0, "op": ">", "label": "Memory saturation / suspected leak", "unit": "%",
                "anomaly_type": "memory_saturation", "risk_level": "low",
                "sim_nominal_range": [35.0, 65.0], "sim_spike_range": [93.0, 99.0],
            },
            "disk_io_wait_ms": {
                "value": 150.0, "op": ">", "label": "Disk I/O latency spike", "unit": "ms",
                "anomaly_type": "io_latency_spike", "risk_level": "low",
                "sim_nominal_range": [5.0, 40.0], "sim_spike_range": [155.0, 220.0],
            },
            "rack_power_kw": {
                "value": 12.0, "op": ">", "label": "Rack power draw over capacity", "unit": "kW",
                "anomaly_type": "power_overdraw", "risk_level": "high",
                "sim_nominal_range": [6.0, 9.5], "sim_spike_range": [12.5, 15.0],
            },
        },
    ),
    "water_env": DomainConfig(
        domain_id="water_env",
        label="Water / Environmental",
        device_label="Gauge Station",
        device_id_prefixes=["GAUGE-CHOBAR", "GAUGE-BAGMATI", "GAUGE-RESERVOIR"],
        tag_aliases=["water_env", "water", "river", "flood", "reservoir", "rainfall", "spillway"],
        diagnostic_persona="You are a hydrology and flood-control systems engineer.",
        metric_thresholds={
            "river_level_m": {
                "value": 4.5, "op": ">", "label": "River level above flood threshold", "unit": "m",
                "anomaly_type": "flood_risk", "risk_level": "high",
                "sim_nominal_range": [1.5, 3.2], "sim_spike_range": [4.7, 5.6],
            },
            "flow_rate_m3s": {
                "value": 350.0, "op": ">", "label": "Flow rate exceeds spillway capacity", "unit": "m³/s",
                "anomaly_type": "spillway_overflow", "risk_level": "high",
                "sim_nominal_range": [120.0, 250.0], "sim_spike_range": [360.0, 420.0],
            },
            "turbidity_ntu": {
                "value": 50.0, "op": ">", "label": "Turbidity spike (possible contamination)", "unit": "NTU",
                "anomaly_type": "water_contamination", "risk_level": "high",
                "sim_nominal_range": [5.0, 25.0], "sim_spike_range": [55.0, 80.0],
            },
            "rainfall_mm_24h": {
                "value": 150.0, "op": ">", "label": "24h rainfall exceeds saturation threshold", "unit": "mm",
                "anomaly_type": "rainfall_saturation", "risk_level": "low",
                "sim_nominal_range": [10.0, 70.0], "sim_spike_range": [155.0, 210.0],
            },
        },
    ),
    # -----------------------------------------------------------------------
    # Domain 4: seismic_gas  —  Seismic / Gas Station
    # Thresholds are illustrative, not engineering-validated.
    # -----------------------------------------------------------------------
    "seismic_gas": DomainConfig(
        domain_id="seismic_gas",
        label="Seismic / Gas Station",
        device_label="Sensor Unit",
        device_id_prefixes=["SGS-NORTH", "SGS-SOUTH", "SGS-EAST", "SGS-WEST", "SGS-CENTRAL"],
        tag_aliases=["seismic_gas", "gas_station", "earthquake", "pga", "gas_lel", "pressure", "sgs"],
        diagnostic_persona=(
            "You are a seismic-safety and gas-infrastructure engineer specialising in "
            "automatic shut-off systems and post-earthquake site assessment."
        ),
        metric_thresholds={
            "pga_g": {
                "value": 0.10, "op": ">", "label": "Peak ground acceleration above shut-off threshold", "unit": "g",
                "anomaly_type": "seismic_shaking", "risk_level": "high",
                "sim_nominal_range": [0.001, 0.02], "sim_spike_range": [0.12, 0.40],
            },
            "gas_lel_pct": {
                "value": 10.0, "op": ">", "label": "Gas concentration above 10 % LEL", "unit": "% LEL",
                "anomaly_type": "gas_leak", "risk_level": "high",
                "sim_nominal_range": [0.0, 4.0], "sim_spike_range": [12.0, 40.0],
            },
            "line_pressure_kpa": {
                "value": 150.0, "op": "<", "label": "Line pressure below minimum service level", "unit": "kPa",
                "anomaly_type": "pressure_loss", "risk_level": "high",
                "sim_nominal_range": [200.0, 260.0], "sim_spike_range": [60.0, 140.0],
            },
        },
        reflex_rules={
            "pga_g": {"op": ">", "value": 0.10, "action": "Close gas main valve (SIMULATED)"},
            "gas_lel_pct": {"op": ">", "value": 10.0, "action": "Close gas main valve and isolate dispenser power (SIMULATED)"},
        },
    ),
    # -----------------------------------------------------------------------
    # Domain 5: dam_flood  —  Dam / Flood Control
    # Thresholds are illustrative, not engineering-validated.
    # -----------------------------------------------------------------------
    "dam_flood": DomainConfig(
        domain_id="dam_flood",
        label="Dam / Flood Control",
        device_label="Dam Gate Station",
        device_id_prefixes=["DAM-MAIN", "DAM-AUX", "DAM-GATE", "DAM-NORTH", "DAM-SOUTH"],
        tag_aliases=["dam_flood", "reservoir_gate", "spillway_gate", "inflow", "downstream", "dam_flood_unit"],
        diagnostic_persona=(
            "You are a dam-safety and flood-control engineer specialising in reservoir "
            "operations, gate management, and downstream flood-risk mitigation."
        ),
        metric_thresholds={
            "reservoir_level_m": {
                "value": 98.0, "op": ">", "label": "Reservoir level above normal operating maximum", "unit": "m",
                "anomaly_type": "reservoir_high", "risk_level": "high",
                "sim_nominal_range": [90.0, 96.0], "sim_spike_range": [98.5, 101.0],
            },
            "inflow_m3s": {
                "value": 1200.0, "op": ">", "label": "Inflow rate exceeds safe spillway design capacity", "unit": "m³/s",
                "anomaly_type": "inflow_surge", "risk_level": "high",
                "sim_nominal_range": [200.0, 800.0], "sim_spike_range": [1250.0, 2000.0],
            },
            "downstream_level_m": {
                "value": 7.5, "op": ">", "label": "Downstream gauge above flood-warning level", "unit": "m",
                "anomaly_type": "downstream_flood_risk", "risk_level": "high",
                "sim_nominal_range": [2.0, 5.0], "sim_spike_range": [7.8, 10.0],
            },
        },
        reflex_rules={
            "downstream_level_m": {"op": ">", "value": 7.5, "action": "Sound downstream warning siren (SIMULATED)"},
        },
    ),
}


def get_domain_config(domain_id: str) -> DomainConfig:
    """Fetch a domain's config, falling back to energy_grid if unknown."""
    return DOMAIN_REGISTRY.get(domain_id, DOMAIN_REGISTRY["energy_grid"])


def get_sim_range(rule: Dict[str, Any], spike: bool) -> tuple[float, float]:
    """Public accessor for app.py's telemetry simulator."""
    return _sim_range(rule, spike)


__all__ = [
    "DomainConfig",
    "DomainClassification",
    "DOMAIN_REGISTRY",
    "get_domain_config",
    "get_sim_range",
]
