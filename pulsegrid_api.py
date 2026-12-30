"""PulseGrid API — FastAPI backend serving the HTML dashboard and live LangGraph pipeline execution.

Runs on port 8502:
    python -m uvicorn pulsegrid_api:app --port 8502
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# Ensure stdout uses UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Import project modules
from db_memory import init_db, save_intervention
from domain_config import DOMAIN_REGISTRY, get_domain_config
from intervention_agent import get_report, intervention_evaluation_node, list_reports, record_operator_feedback
from nodes import (
    domain_router_node,
    investigation_node,
    monitoring_node,
    preventive_intervention_node,
)
from simulator import generate_domain_telemetry
from state import AgentState

init_db()

app = FastAPI(title="PulseGrid AI Server", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CASES_FILE = Path(__file__).parent / "ui_cases.json"
HTML_FILE = Path(__file__).parent / "pulsegrid_ui.html"


def load_cases() -> List[Dict[str, Any]]:
    if not CASES_FILE.exists():
        return []
    try:
        data = json.loads(CASES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_cases(cases: List[Dict[str, Any]]) -> None:
    CASES_FILE.write_text(json.dumps(cases, indent=2), encoding="utf-8")


class RunRequest(BaseModel):
    domain: str
    device: Optional[str] = None
    metric: str
    value: float
    outcome: str = "unverified"


class DecisionRequest(BaseModel):
    case_id: Any
    decision: str


class FeedbackRequest(BaseModel):
    feedback: str


@app.get("/api/reports")
async def api_list_reports(domain: Optional[str] = None, limit: int = 20):
    return list_reports(domain=domain, limit=limit)


@app.get("/api/reports/{outcome_id}")
async def api_get_report(outcome_id: int):
    rep = get_report(outcome_id)
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    return rep


@app.post("/api/reports/{outcome_id}/feedback")
async def api_report_feedback(outcome_id: int, req: FeedbackRequest):
    try:
        rep = record_operator_feedback(outcome_id, req.feedback)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found")
    return rep


@app.get("/", response_class=HTMLResponse)
async def get_index():
    if not HTML_FILE.exists():
        raise HTTPException(status_code=404, detail="pulsegrid_ui.html not found")
    return FileResponse(HTML_FILE, media_type="text/html")


@app.get("/api/health")
async def health():
    return {"ok": True, "model": os.environ.get("PULSEGRID_MODEL", "qwen2.5")}


@app.get("/api/cases")
async def get_cases():
    return load_cases()


@app.post("/api/decision")
async def handle_decision(req: DecisionRequest):
    cases = load_cases()
    matched = None
    for c in cases:
        if str(c.get("id")) == str(req.case_id):
            c["decision"] = req.decision
            matched = c
            break

    if matched:
        domain = matched.get("domain", "water_env")
        anomaly_type = matched.get("anomaly_type", "anomaly")
        action = matched.get("action", "Maintenance Action")
        if req.decision == "approved":
            iid = save_intervention(anomaly_type=anomaly_type, action_taken=action, outcome_score=0.95, domain=domain)
        elif req.decision == "rejected":
            iid = save_intervention(anomaly_type=anomaly_type, action_taken=f"[REJECTED] {action}", outcome_score=0.20, domain=domain)
        else:
            iid = None

        import intervention_agent as ia
        outcome = matched.get("demo_outcome", "unverified")
        before_tel = matched.get("telemetry_data") or {
            "domain": domain,
            "device_id": matched.get("device", ""),
            "metrics": {matched.get("metric", ""): matched.get("value", 0)},
        }
        after_tel = (
            ia.simulate_post_action(before_tel, domain, outcome)
            if (req.decision == "approved" and outcome != "unverified")
            else None
        )
        rep = ia.build_report(
            domain=domain,
            before_telemetry=before_tel,
            after_telemetry=after_tel,
            action_taken=action,
            action_source="pulsegrid_plan",
            approval_status=req.decision,
            data_label="simulated",
            incident_id=str(matched.get("id")),
            diagnosis=matched.get("root_cause", ""),
        )
        oid = ia.save_report(rep, intervention_id=iid)
        rep["outcome_id"] = oid
        rep_saved = ia.get_report(oid) or rep
        ds = ia.compute_display_state(rep_saved)
        matched["intervention_report"] = rep_saved
        matched["display_state"] = ds
        save_cases(cases)
        return {"ok": True, "intervention_report": rep_saved, "display_state": ds}

    return {"ok": True}


async def sse_pipeline_runner(req: RunRequest) -> AsyncGenerator[str, None]:
    t0 = time.perf_counter()

    try:
        # Build input telemetry
        domain = req.domain if req.domain in DOMAIN_REGISTRY else "water_env"
        try:
            base_tel = generate_domain_telemetry(domain, spike=False)
        except Exception:
            base_tel = {"domain": domain, "device_id": req.device or "DEV-01", "metrics": {}}

        device_id = req.device or base_tel.get("device_id", "DEV-01")
        metrics = dict(base_tel.get("metrics", {}))
        metrics[req.metric] = float(req.value)

        input_telemetry = {
            "domain": domain,
            "device_id": device_id,
            "metrics": metrics,
            "unit_map": base_tel.get("unit_map", {}),
        }

        outcome = (req.outcome or "unverified").strip().lower()
        if outcome not in ("unverified", "resolved", "partial", "unresolved"):
            outcome = "unverified"

        state: AgentState = {
            "messages": ["[START] Initializing PulseGrid execution."],
            "telemetry_data": input_telemetry,
            "anomaly_detected": False,
            "root_cause": "",
            "proposed_intervention": {},
            "past_interventions": [],
            "status": "monitoring",
            "data_label": "simulated",
        }
        import intervention_agent as ia
        if outcome != "unverified":
            state["post_action_telemetry"] = ia.simulate_post_action(input_telemetry, domain, outcome)

        # Step 0: Router
        yield f"data: {json.dumps({'type': 'step', 'i': 0, 'status': 'act'})}\n\n"
        await asyncio.sleep(0.05)
        router_res = await domain_router_node(state)
        state.update(router_res)
        yield f"data: {json.dumps({'type': 'step', 'i': 0, 'status': 'done'})}\n\n"

        # Step 1: Monitor
        yield f"data: {json.dumps({'type': 'step', 'i': 1, 'status': 'act'})}\n\n"
        await asyncio.sleep(0.05)
        monitor_res = await monitoring_node(state)
        state.update(monitor_res)
        yield f"data: {json.dumps({'type': 'step', 'i': 1, 'status': 'done'})}\n\n"

        anomaly = state.get("anomaly_detected", False)
        if not anomaly:
            # Steps 2-6 are skipped
            for i in range(2, 7):
                yield f"data: {json.dumps({'type': 'step', 'i': i, 'status': 'skip'})}\n\n"
                await asyncio.sleep(0.02)
        else:
            # Step 2: Investigator
            yield f"data: {json.dumps({'type': 'step', 'i': 2, 'status': 'act'})}\n\n"
            invest_res = await investigation_node(state)
            state.update(invest_res)
            yield f"data: {json.dumps({'type': 'step', 'i': 2, 'status': 'done'})}\n\n"

            # Step 3: Planner
            yield f"data: {json.dumps({'type': 'step', 'i': 3, 'status': 'act'})}\n\n"
            plan_res = await preventive_intervention_node(state)
            state.update(plan_res)
            yield f"data: {json.dumps({'type': 'step', 'i': 3, 'status': 'done'})}\n\n"

            # Step 4: Risk Gate
            yield f"data: {json.dumps({'type': 'step', 'i': 4, 'status': 'act'})}\n\n"
            is_pending = state.get("status") == "pending_approval"
            if is_pending:
                yield f"data: {json.dumps({'type': 'step', 'i': 4, 'status': 'wait'})}\n\n"
                # Step 5: Memory is waiting for human operator approval
                yield f"data: {json.dumps({'type': 'step', 'i': 5, 'status': 'wait'})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'step', 'i': 4, 'status': 'done'})}\n\n"
                yield f"data: {json.dumps({'type': 'step', 'i': 5, 'status': 'done'})}\n\n"

            # Step 6: Verify (Agent 04)
            yield f"data: {json.dumps({'type': 'step', 'i': 6, 'status': 'act'})}\n\n"
            eval_res = await intervention_evaluation_node(state)
            state.update(eval_res)
            yield f"data: {json.dumps({'type': 'step', 'i': 6, 'status': 'done'})}\n\n"

        latency_ms = (time.perf_counter() - t0) * 1000.0

        cases = load_cases()
        next_id = len(cases) + 1

        proposed = state.get("proposed_intervention", {})
        action = proposed.get("action", "")
        cost = proposed.get("cost", 0)
        expected_impact = proposed.get("expected_impact", "")
        risk_level = state.get("detected_risk_level") or state.get("risk_level") or ("high" if state.get("status") == "pending_approval" else "low")
        decision = "pending" if state.get("status") == "pending_approval" else ("approved" if anomaly else "none")

        case_obj = {
            "id": next_id,
            "t": int(time.time()),
            "domain": domain,
            "value": float(req.value),
            "anomaly": bool(anomaly),
            "risk": risk_level,
            "decision": decision,
            "source": state.get("diagnosis_source") or ("llm" if anomaly else "none"),
            "latency_ms": round(latency_ms, 1),
            "root_cause": state.get("root_cause", ""),
            "action": action,
            "cost": cost,
            "expected_impact": expected_impact,
            "status": state.get("status", "complete"),
            "anomaly_type": state.get("detected_anomaly_type") or state.get("anomaly_type", ""),
            "reflex_action": state.get("reflex_action", ""),
            "reflex_time_ms": state.get("reflex_time_ms", 0.0) if state.get("reflex_action") else None,
            "intervention_report": state.get("intervention_report"),
            "display_state": ia.compute_display_state(state.get("intervention_report")),
            "demo_outcome": outcome,
            "telemetry_data": input_telemetry,
        }

        cases.append(case_obj)
        save_cases(cases)

        yield f"data: {json.dumps({'type': 'final', 'case': case_obj})}\n\n"
    except Exception as e:
        logger.exception("Error in SSE pipeline runner")
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"


@app.post("/api/run")
async def run_telemetry(req: RunRequest):
    return StreamingResponse(sse_pipeline_runner(req), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("pulsegrid_api:app", host="0.0.0.0", port=8502, reload=False)

