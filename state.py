"""State definition for the PulseGrid AI multi-agent workflow."""

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict


class TelemetryPayload(TypedDict, total=False):
    """Generic, domain-agnostic telemetry payload."""
    domain: str           # e.g. "energy_grid", "datacenter", "water_env"
    device_id: str        # replaces substation_id, generic across domains
    metrics: Dict[str, float]  # e.g. {"temperature_c": 84.0, "voltage_kv": 213.5}
    unit_map: Dict[str, str]   # e.g. {"temperature_c": "°C"}


class ProposedIntervention(TypedDict, total=False):
    """Schema for a proposed grid intervention action."""
    action: str
    cost: float
    expected_impact: str


# Status values representing the lifecycle of the workflow
WorkflowStatus = Literal["monitoring", "investigating", "intervening", "pending_approval", "complete", "rejected"]


class AgentState(TypedDict, total=False):
    """Shared state object passed across nodes in the PulseGrid AI workflow.

    Attributes:
        messages: List of messages/logs appended via operator.add reducer across nodes.
        telemetry_data: Dict containing sensor/time-series reading (legacy or TelemetryPayload).
        resolved_domain: Str identifier of the resolved operational domain.
        anomaly_detected: Bool flag indicating whether an anomaly was detected.
        root_cause: Str explanation of the diagnosed issue.
        proposed_intervention: Dict containing intervention details (action, cost, expected_impact).
        past_interventions: List of dicts retrieved from database memory.
        status: Str representing current phase (monitoring, investigating, intervening, complete).
    """

    messages: Annotated[List[Any], operator.add]
    telemetry_data: Dict[str, Any]
    resolved_domain: str
    detected_anomaly_type: str
    detected_risk_level: str
    violations: List[str]        # human-readable breached limits (fed to the LLM prompts)
    breached_metrics: List[str]  # metric names that breached their limits
    reflex_action: str           # pre-approved simulated reflex action, if fired
    reflex_time_ms: float        # reflex evaluation/execution time in ms
    reflex_decision: str         # 'reflex_executed' when reflex fired, else ''
    post_action_telemetry: Dict[str, Any]
    control_system_action: str
    action_taken: str
    action_source: str
    approval_status: str
    data_label: str
    incident_id: str
    intervention_id: int
    intervention_report: Dict[str, Any]
    intervention_outcome_status: str
    diagnosis_source: str   # 'llm' | 'fallback'
    plan_source: str        # 'llm' | 'precedent' | 'default'
    event_id: int           # pipeline_events row id (metrics.py)
    anomaly_detected: bool
    root_cause: str
    proposed_intervention: Dict[str, Any]
    past_interventions: List[Dict[str, Any]]
    status: Literal["monitoring", "investigating", "intervening", "pending_approval", "complete", "rejected"] | str


__all__ = ["AgentState", "ProposedIntervention", "TelemetryPayload", "WorkflowStatus"]

