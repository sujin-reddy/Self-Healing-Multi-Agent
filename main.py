"""Main LangGraph workflow wiring and execution pipeline for PulseGrid AI.

Single source of truth for the graph (graph.py re-exports from here).
Every run is timed and recorded in the metrics log (metrics.py).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import time
from typing import Any, Dict, Literal, Optional

from langgraph.graph import END, StateGraph

from intervention_agent import intervention_evaluation_node
from metrics import log_pipeline_run
from nodes import domain_router_node, investigation_node, monitoring_node, preventive_intervention_node
from state import AgentState


def check_anomaly_condition(state: AgentState) -> Literal["investigate", "__end__"]:
    """Conditional router from monitor node: anomaly -> investigate, else END."""
    if state.get("anomaly_detected", False):
        return "investigate"
    return END


# 1. Instantiate StateGraph with shared AgentState
workflow = StateGraph(AgentState)

# 2. Nodes: domain_router -> monitor -> (investigate -> intervene -> evaluate)
workflow.add_node("domain_router", domain_router_node)
workflow.add_node("monitor", monitoring_node)
workflow.add_node("investigate", investigation_node)
workflow.add_node("intervene", preventive_intervention_node)
workflow.add_node("evaluate", intervention_evaluation_node)

# 3. Entry point: classify domain BEFORE thresholding
workflow.set_entry_point("domain_router")
workflow.add_edge("domain_router", "monitor")

# 4. Conditional edge from monitor
workflow.add_conditional_edges(
    "monitor",
    check_anomaly_condition,
    {
        "investigate": "investigate",
        END: END,
    },
)

# 5. Direct edges: investigate -> intervene -> evaluate -> END
workflow.add_edge("investigate", "intervene")
workflow.add_edge("intervene", "evaluate")
workflow.add_edge("evaluate", END)

# 6. Compile
app_graph = workflow.compile()


def _initial_state(input_telemetry: Dict[str, Any]) -> AgentState:
    return {
        "messages": ["[START] Initializing PulseGrid pipeline execution."],
        "telemetry_data": input_telemetry,
        "anomaly_detected": False,
        "root_cause": "",
        "proposed_intervention": {},
        "past_interventions": [],
        "status": "monitoring",
    }


async def arun_pipeline(input_telemetry: Dict[str, Any], ground_truth: Optional[bool] = None) -> AgentState:
    """Execute the compiled graph, time it, and log the run.

    ground_truth: True/False when the caller knows whether an anomaly was
    injected (simulator); None when unknown (real telemetry).
    """
    t0 = time.perf_counter()
    final_state = await app_graph.ainvoke(_initial_state(input_telemetry))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    try:
        final_state["event_id"] = log_pipeline_run(final_state, latency_ms, ground_truth)
    except Exception:  # metrics must never break the pipeline
        pass
    return final_state


def run_pipeline(input_telemetry: Dict[str, Any], ground_truth: Optional[bool] = None) -> AgentState:
    """Sync wrapper; safe inside an existing event loop (Streamlit / Jupyter)."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, arun_pipeline(input_telemetry, ground_truth)).result()
    return asyncio.run(arun_pipeline(input_telemetry, ground_truth))


if __name__ == "__main__":
    sample_telemetry = {
        "domain": "energy_grid",
        "device_id": "SUB-NORTH-04",
        "metrics": {
            "temperature_c": 84.0, "voltage_kv": 213.5, "frequency_hz": 59.75,
            "load_mw": 169.0, "power_factor": 0.82,
        },
    }
    print("Running PulseGrid AI pipeline via main.py...")
    result_state = run_pipeline(sample_telemetry, ground_truth=True)
    print(f"Status: {result_state.get('status')}")
    print(f"Anomaly Detected: {result_state.get('anomaly_detected')}")
    print(f"Root Cause: {result_state.get('root_cause')}")
    print(f"Proposed Intervention: {result_state.get('proposed_intervention')}")
    print(f"Event ID: {result_state.get('event_id')}")
