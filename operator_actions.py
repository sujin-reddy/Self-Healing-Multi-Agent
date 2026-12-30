"""Operator decisions on pending high-risk actions (used by the dashboard and experiments)."""

from __future__ import annotations

from typing import Any, Dict

from db_memory import save_intervention
from intervention_agent import build_report, save_report
from metrics import log_decision


def resolve_pending(result_state: Dict[str, Any], decision: str) -> Dict[str, Any]:
    """Apply an operator decision ('approved' | 'rejected') to a pending action.

    approved -> saved to memory as a successful precedent (outcome 0.95) and marked complete
    rejected -> saved as '[REJECTED] ...' with outcome 0.2: kept for audit, never retrieved
                as a precedent (retrieval requires >= 0.7)
    Returns the updated result state.
    """
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    proposed = result_state.get("proposed_intervention", {}) or {}
    anomaly_type = result_state.get("detected_anomaly_type") or "general_anomaly"
    domain = result_state.get("resolved_domain") or "energy_grid"
    action = proposed.get("action", "N/A")

    if decision == "approved":
        iid = save_intervention(anomaly_type=anomaly_type, action_taken=action, outcome_score=0.95, domain=domain)
        new_status = "complete"
    else:
        iid = save_intervention(anomaly_type=anomaly_type, action_taken=f"[REJECTED] {action}", outcome_score=0.2, domain=domain)
        new_status = "rejected"

    prev_rep = result_state.get("intervention_report") or {}
    inc_id = prev_rep.get("incident_id") or result_state.get("incident_id")
    if inc_id:
        rep = build_report(
            domain=domain,
            before_telemetry=result_state.get("telemetry_data") or {},
            after_telemetry=result_state.get("post_action_telemetry"),
            breached_metrics=result_state.get("breached_metrics"),
            action_taken=action,
            action_source=result_state.get("action_source") or "pulsegrid_plan",
            approval_status=decision,
            data_label=result_state.get("data_label") or "simulated",
            incident_id=inc_id,
            diagnosis=result_state.get("root_cause"),
        )
        oid = save_report(rep, intervention_id=iid)
        rep["outcome_id"] = oid
        result_state = {**result_state, "intervention_report": rep, "intervention_outcome_status": rep["outcome_status"]}

    log_decision(result_state.get("event_id"), decision)
    return {**result_state, "status": new_status}


__all__ = ["resolve_pending"]
