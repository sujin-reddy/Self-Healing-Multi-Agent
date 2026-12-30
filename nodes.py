"""Asynchronous worker nodes for PulseGrid AI LangGraph workflow.

Agents for Detection, Analysis & Preventive Interventions.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from db_memory import get_past_interventions, save_intervention
from domain_config import DOMAIN_REGISTRY, DomainClassification, get_domain_config
from reflex import evaluate_reflex
from state import AgentState, ProposedIntervention, TelemetryPayload

logger = logging.getLogger("pulsegrid.nodes")

# Prompt generation used for the LLM calls (written to experiment config.json).
#   v1-ungrounded : the LLM saw the whole reading + anomaly type, but not which limits were breached
#   v2-grounded   : the LLM is told exactly which limits were breached; other readings are stated to be normal
PROMPT_VERSION = "v2-grounded"


def _get_llm(model_name: str | None = None) -> ChatOllama:
    """Instantiate the local ChatOllama model.

    Environment knobs (all optional):
      PULSEGRID_DISABLE_LLM=1     force the deterministic fallback (no Ollama calls)
      PULSEGRID_MODEL             model tag, e.g. qwen2.5 (default) or qwen2.5:3b (faster on CPU)
      PULSEGRID_LLM_TIMEOUT       seconds before a call is abandoned -> fallback (default 180)
      PULSEGRID_KEEP_ALIVE        how long Ollama keeps the model loaded (default 30m)
      PULSEGRID_NUM_PREDICT       max generated tokens per call (default 256)
    """
    if os.environ.get("PULSEGRID_DISABLE_LLM") == "1":
        raise RuntimeError("LLM disabled via PULSEGRID_DISABLE_LLM")
    model = os.environ.get("PULSEGRID_MODEL") or model_name or "qwen2.5"
    timeout = float(os.environ.get("PULSEGRID_LLM_TIMEOUT", "180"))
    return ChatOllama(
        model=model,
        temperature=0.2,
        keep_alive=os.environ.get("PULSEGRID_KEEP_ALIVE", "30m"),
        num_predict=int(os.environ.get("PULSEGRID_NUM_PREDICT", "256")),
        client_kwargs={"timeout": timeout},
    )


def _normalize_telemetry(telemetry: Dict[str, Any]) -> TelemetryPayload:
    """Normalize incoming telemetry dictionary to a generic TelemetryPayload.

    - If incoming dict has "metrics" dict, extract numeric metrics from it.
    - Else (legacy flat grid-only dict with substation_id, voltage_kv, etc.), wrap it:
      domain="energy_grid", device_id=telemetry.get("substation_id", "UNKNOWN"),
      metrics = every numeric key except substation_id / device_id / domain.
    """
    if not isinstance(telemetry, dict):
        return {
            "domain": "energy_grid",
            "device_id": "UNKNOWN",
            "metrics": {},
            "unit_map": {},
        }

    domain = str(telemetry.get("domain", "energy_grid"))
    device_id = str(telemetry.get("device_id", telemetry.get("substation_id", "UNKNOWN")))
    unit_map = (
        {str(k): str(v) for k, v in telemetry.get("unit_map", {}).items()}
        if isinstance(telemetry.get("unit_map"), dict)
        else {}
    )

    if "metrics" in telemetry and isinstance(telemetry["metrics"], dict):
        raw_metrics = telemetry["metrics"]
        metrics = {
            str(k): float(v)
            for k, v in raw_metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
    else:
        metrics = {
            str(k): float(v)
            for k, v in telemetry.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("substation_id", "device_id", "domain")
        }

    return {
        "domain": domain,
        "device_id": device_id,
        "metrics": metrics,
        "unit_map": unit_map,
    }


def _extract_anomaly_type(telemetry: Dict[str, Any], domain: str = "energy_grid") -> str:
    """Derive standard anomaly category tag from telemetry values, domain-aware.

    Kept as a fallback for any caller that invokes a node directly without
    going through monitoring_node first (e.g. investigation_node called in
    isolation) — normal graph runs get detected_anomaly_type from state
    instead, set once by monitoring_node, avoiding duplicated logic.
    """
    if not isinstance(telemetry, dict):
        return "general_anomaly"
    metrics = telemetry.get("metrics") if isinstance(telemetry.get("metrics"), dict) else telemetry
    domain_cfg = get_domain_config(domain)
    for metric_name, rule in domain_cfg.metric_thresholds.items():
        if metric_name not in metrics:
            continue
        try:
            val = float(metrics[metric_name])
        except (TypeError, ValueError):
            continue
        op = rule.get("op", ">")
        threshold_val = float(rule.get("value", 0.0))
        if (op == ">" and val > threshold_val) or (op == "<" and val < threshold_val):
            return rule.get("anomaly_type", "general_anomaly")
        if "secondary_op" in rule and "secondary_value" in rule:
            sec_op = rule["secondary_op"]
            sec_val = float(rule["secondary_value"])
            if (sec_op == ">" and val > sec_val) or (sec_op == "<" and val < sec_val):
                return rule.get("secondary_anomaly_type", rule.get("anomaly_type", "general_anomaly"))
    return "general_anomaly"


# =====================================================================
# Node 0: Domain Router Node
# =====================================================================
async def domain_router_node(state: AgentState) -> Dict[str, Any]:
    """Node 0: Route incoming telemetry to the appropriate operating domain.

    Resolution order:
      a. FAST PATH (fast-tag): Explicit 'domain' key in payload matching DOMAIN_REGISTRY.
      b. FAST PATH (fast-alias): device_id or metric keys match tag_aliases.
      c. LLM FALLBACK (llm-fallback): Structured output classification via Qwen 2.5.
      d. DEFAULT (default): Fallback to 'energy_grid' with warning log.
    """
    raw_telemetry = state.get("telemetry_data") or {}
    resolved: str | None = None
    path_used: str = "default"
    log_msg: str = ""

    # a. FAST PATH: explicit domain key matching DOMAIN_REGISTRY id
    if "domain" in raw_telemetry and str(raw_telemetry["domain"]).strip().lower() in DOMAIN_REGISTRY:
        resolved = str(raw_telemetry["domain"]).strip().lower()
        path_used = "fast-tag"
        log_msg = f"[DOMAIN_ROUTER] [FAST-PATH: fast-tag] Telemetry payload explicitly specifies domain: '{resolved}'."

    # b. FAST PATH: check payload keys/device_id against domain tag_aliases using whole tokens
    if not resolved:
        import re
        device_id = str(raw_telemetry.get("device_id", raw_telemetry.get("substation_id", ""))).lower()
        if "metrics" in raw_telemetry and isinstance(raw_telemetry["metrics"], dict):
            metric_keys = [str(k).lower() for k in raw_telemetry["metrics"].keys()]
        else:
            metric_keys = [str(k).lower() for k in raw_telemetry.keys() if k not in ("substation_id", "device_id", "domain")]

        # Split device_id and metric names on _ and - into distinct whole tokens
        raw_items = [device_id] + metric_keys
        tokens = set()
        for item in raw_items:
            # Add the un-split full token (e.g. 'dam_flood_unit' if alias matches compound)
            tokens.add(item)
            # Add constituent parts split on _ and -
            for sub in re.split(r'[_\-]+', item):
                if sub:
                    tokens.add(sub)

        for domain_id, config in DOMAIN_REGISTRY.items():
            for alias in config.tag_aliases:
                alias_lower = alias.lower()
                # Exact match against whole tokens (or compound alias in tokens)
                if alias_lower in tokens:
                    resolved = domain_id
                    path_used = "fast-alias"
                    log_msg = f"[DOMAIN_ROUTER] [FAST-PATH: fast-alias] Matched tag alias '{alias}' in device/metrics; routed to domain: '{resolved}'."
                    break
            if resolved:
                break

    # c. LLM FALLBACK: call LLM once with DomainClassification structured output
    if not resolved:
        try:
            llm = _get_llm(model_name="qwen2.5")
            structured_llm = llm.with_structured_output(DomainClassification)
            prompt = (
                f"Analyze this telemetry packet metadata and classify it into the best operating domain:\n"
                f"Device ID: {raw_telemetry.get('device_id', raw_telemetry.get('substation_id', 'UNKNOWN'))}\n"
                f"Payload Content: {raw_telemetry}\n"
                f"Candidate domains: {list(DOMAIN_REGISTRY.keys())}"
            )
            res: DomainClassification = await structured_llm.ainvoke(prompt)
            if res and res.domain_id in DOMAIN_REGISTRY:
                resolved = res.domain_id
                path_used = "llm-fallback"
                log_msg = f"[DOMAIN_ROUTER] [FALLBACK: llm-fallback] Classified by Qwen 2.5 as '{resolved}' (confidence: {res.confidence:.2f})."
            else:
                raise ValueError(f"Unknown domain returned by LLM: {res}")
        except Exception as exc:
            resolved = "energy_grid"
            path_used = "default"
            log_msg = f"[DOMAIN_ROUTER] [WARNING: default] LLM domain classification failed ({exc}); defaulted to '{resolved}'."

    if not resolved:
        resolved = "energy_grid"
        path_used = "default"
        log_msg = f"[DOMAIN_ROUTER] [WARNING: default] No match found; defaulted to '{resolved}'."

    return {
        "resolved_domain": resolved,
        "messages": [log_msg],
    }


# =====================================================================
# Node 1: Monitoring Node
# =====================================================================
async def monitoring_node(state: AgentState) -> Dict[str, Any]:
    """Node 1: Monitor telemetry data and detect threshold violations based on domain_config."""
    raw_telemetry = state.get("telemetry_data") or {}
    resolved_domain = state.get("resolved_domain") or "energy_grid"
    domain_cfg = get_domain_config(resolved_domain)

    normalized = _normalize_telemetry(raw_telemetry)
    if "domain" not in raw_telemetry:
        normalized["domain"] = resolved_domain

    metrics = normalized.get("metrics", {})
    thresholds = domain_cfg.metric_thresholds

    anomaly_detected = False
    violations: List[str] = []
    breached_metrics: List[str] = []
    detected_anomaly_type = "general_anomaly"
    detected_risk_level = "low"

    for metric_name, val in metrics.items():
        if metric_name not in thresholds:
            continue
        rule = thresholds[metric_name]
        val_float = float(val)
        unit = rule.get("unit", "")
        unit_str = f" {unit}" if unit and not unit.startswith("°") else unit
        label = rule.get("label", metric_name)
        op = rule.get("op", ">")
        threshold_val = float(rule.get("value", 0.0))

        violation_found = False
        active_label = label
        active_op = op
        active_threshold = threshold_val
        active_anomaly_type = rule.get("anomaly_type", "general_anomaly")
        active_risk_level = rule.get("risk_level", "low")

        # Primary rule check
        if op == ">" and val_float > threshold_val:
            violation_found = True
        elif op == "<" and val_float < threshold_val:
            violation_found = True

        # Secondary rule check (e.g. overvoltage surge on voltage_kv)
        if not violation_found and "secondary_op" in rule and "secondary_value" in rule:
            sec_op = rule["secondary_op"]
            sec_val = float(rule["secondary_value"])
            sec_label = rule.get("secondary_label", label)
            if sec_op == ">" and val_float > sec_val:
                violation_found = True
                active_label = sec_label
                active_op = sec_op
                active_threshold = sec_val
                active_anomaly_type = rule.get("secondary_anomaly_type", active_anomaly_type)
                active_risk_level = rule.get("secondary_risk_level", active_risk_level)
            elif sec_op == "<" and val_float < sec_val:
                violation_found = True
                active_label = sec_label
                active_op = sec_op
                active_threshold = sec_val
                active_anomaly_type = rule.get("secondary_anomaly_type", active_anomaly_type)
                active_risk_level = rule.get("secondary_risk_level", active_risk_level)

        if violation_found:
            anomaly_detected = True
            breached_metrics.append(metric_name)
            if detected_anomaly_type == "general_anomaly":
                detected_anomaly_type = active_anomaly_type
            # Escalate only — one high-risk violation makes the whole event high-risk,
            # even if other violated metrics on the same reading are individually low-risk.
            if active_risk_level == "high":
                detected_risk_level = "high"
            if resolved_domain == "energy_grid":
                if metric_name == "value":
                    violations.append(f"Metric value {val_float:.1f} exceeded threshold {int(threshold_val)}")
                elif metric_name == "voltage_kv":
                    violations.append(f"{active_label}: {val_float:.1f} kV ({active_op} {active_threshold:.1f} kV)")
                elif metric_name == "temperature_c":
                    violations.append(f"{active_label}: {val_float:.1f}°C ({active_op} {active_threshold:.1f}°C)")
                elif metric_name == "frequency_hz":
                    violations.append(f"{active_label}: {val_float:.2f} Hz ({active_op} {active_threshold:.2f} Hz)")
                elif metric_name == "load_mw":
                    violations.append(f"{active_label}: {val_float:.1f} MW ({active_op} {active_threshold:.1f} MW)")
                elif metric_name == "power_factor":
                    violations.append(f"{active_label}: {val_float:.2f} ({active_op} {active_threshold:.2f})")
                else:
                    violations.append(f"{active_label}: {val_float:.1f}{unit_str} ({active_op} {active_threshold:.1f}{unit_str})")
            else:
                unit_fmt = f"{unit_str}" if unit_str else ""
                violations.append(f"{metric_name} ({active_label}): {val_float:.1f}{unit_fmt} ({active_op} {active_threshold:.1f}{unit_fmt})")

    if anomaly_detected:
        log_msg = f"[MONITOR] [ALERT] Anomaly detected: {'; '.join(violations)}."
        new_status = "investigating"
    else:
        log_msg = f"[MONITOR] [NOMINAL] Telemetry within acceptable thresholds."
        new_status = "monitoring"

    reflex_res = evaluate_reflex(resolved_domain, metrics) or {}
    if reflex_res:
        log_msg += f" [REFLEX (SIMULATED)] {reflex_res['reflex_action']} in {reflex_res['reflex_time_ms']:.3f} ms."

    return {
        "anomaly_detected": anomaly_detected,
        "detected_anomaly_type": detected_anomaly_type if anomaly_detected else "",
        "detected_risk_level": detected_risk_level if anomaly_detected else "",
        "violations": violations,
        "breached_metrics": breached_metrics,
        "reflex_action": reflex_res.get("reflex_action", ""),
        "reflex_time_ms": reflex_res.get("reflex_time_ms", 0.0),
        "reflex_decision": reflex_res.get("decision", ""),
        "status": new_status,
        "messages": [log_msg],
    }


def _breach_context(state: AgentState) -> str:
    """Prompt text telling the LLM exactly which limits were breached.

    Without this the model sees every reading and tends to blame normal ones
    (e.g. calling a 0.98 power factor "suboptimal"). Returns "" when the
    monitor's breach list is unavailable (node called in isolation).
    """
    violations = state.get("violations") or []
    if not violations:
        return ""
    bullet_list = "\n".join(f"- {v}" for v in violations)
    return (
        "Limits breached (this is what triggered the alert):\n"
        f"{bullet_list}\n"
        "Every other reading in the dataset is within its normal limits and is NOT part of the cause. "
        "Do not describe a within-limit reading as high, low, elevated or suboptimal.\n\n"
    )


# =====================================================================
# Node 2: Investigation Node
# =====================================================================
async def investigation_node(state: AgentState) -> Dict[str, Any]:
    """Node 2: Perform root-cause analysis via local LLM or deterministic rule fallback."""
    if not state.get("anomaly_detected", False):
        return {
            "root_cause": "No anomaly detected during monitoring.",
            "status": "monitoring",
            "messages": ["[INVESTIGATE] Skipped root cause analysis as no anomaly was detected."],
        }

    telemetry = state.get("telemetry_data") or {}
    resolved_domain = state.get("resolved_domain") or "energy_grid"
    domain_cfg = get_domain_config(resolved_domain)
    # Prefer the anomaly type monitoring_node already computed (avoids re-deriving
    # and guarantees consistency); fall back to re-deriving only if called in isolation.
    anomaly_type = state.get("detected_anomaly_type") or _extract_anomaly_type(telemetry, resolved_domain)

    prompt = (
        f"You are the PulseGrid AI {domain_cfg.label} Diagnostic Agent.\n"
        f"Analyze this anomalous telemetry dataset:\n"
        f"{json.dumps(telemetry, indent=2)}\n\n"
        f"Anomaly Classification: {anomaly_type}\n\n"
        f"{_breach_context(state)}"
        f"Provide a concise, engineering-grade diagnosis of the primary root cause and physical mechanism of the breached limit(s) (maximum 2-3 sentences)."
    )

    # Deterministic mock rule fallback, per domain + anomaly type
    fallback_root_causes = {
        "thermal_overload": (
            "Sustained heavy load on feeder line compounded by elevated ambient conditions, "
            "causing localized thermal congestion and core temperature elevation above rated limits."
        ),
        "voltage_sag": (
            "Sudden inductive load ramp or remote line tripping resulting in severe reactive power deficit "
            "and depressed bus voltage."
        ),
        "voltage_surge": (
            "Sudden load rejection or capacitor bank switching transient causing bus voltage to rise above "
            "safe operating limits."
        ),
        "frequency_decay": (
            "Unplanned generation deficit creating an instantaneous supply-demand mismatch "
            "and rate-of-change-of-frequency (RoCoF) decline."
        ),
        "reactive_power_deficit": (
            "Insufficient reactive power compensation under high inductive load, depressing power factor "
            "below the safe operating band."
        ),
        "gpu_thermal_overload": (
            "Sustained high-utilization GPU workload combined with degraded cooling airflow, driving die "
            "temperature past the thermal throttling threshold."
        ),
        "cpu_thermal_overload": (
            "CPU package power draw under sustained load exceeding the rack's cooling capacity, "
            "causing thermal headroom loss."
        ),
        "memory_saturation": (
            "Unreleased memory allocations under sustained request load, consistent with a slow leak "
            "approaching the node's memory ceiling."
        ),
        "io_latency_spike": (
            "Disk queue depth saturation from concurrent I/O-bound processes, causing storage-layer "
            "latency to spike well past nominal service time."
        ),
        "power_overdraw": (
            "Aggregate rack power draw exceeding the provisioned circuit capacity, risking a breaker trip "
            "or PDU overload."
        ),
        "flood_risk": (
            "Upstream rainfall runoff combined with saturated soil conditions raising river stage above the "
            "flood-warning threshold."
        ),
        "spillway_overflow": (
            "Inflow volume exceeding the reservoir's controlled spillway discharge capacity, risking "
            "uncontrolled overtopping."
        ),
        "water_contamination": (
            "Elevated turbidity consistent with upstream sediment runoff or a contamination event affecting "
            "raw water quality."
        ),
        "rainfall_saturation": (
            "Cumulative 24-hour rainfall exceeding the catchment's soil absorption capacity, elevating "
            "runoff and flood risk."
        ),
        # --- seismic_gas domain ---
        "seismic_shaking": (
            "Peak ground acceleration exceeded the automatic shut-off threshold, indicating a seismic "
            "event capable of damaging gas piping joints and dispenser connections."
        ),
        "gas_leak": (
            "Gas concentration above 10 % LEL detected at the sensor array, consistent with a piping "
            "joint failure or dispenser seal breach allowing flammable vapour accumulation."
        ),
        "pressure_loss": (
            "Line pressure dropped below the minimum service level, indicating a pipe rupture, "
            "valve failure, or upstream supply interruption requiring immediate isolation."
        ),
        # --- dam_flood domain ---
        "reservoir_high": (
            "Reservoir level exceeded the normal operating maximum due to sustained high inflow "
            "outpacing controlled gate discharge, raising overtopping risk."
        ),
        "inflow_surge": (
            "Catchment runoff surge drove inflow rates above the spillway's design capacity, "
            "threatening rapid reservoir rise and uncontrolled overtopping."
        ),
        "downstream_flood_risk": (
            "Downstream gauge level exceeded the flood-warning threshold, indicating that gate "
            "discharge or uncontrolled spillway flow is threatening downstream communities."
        ),
        "threshold_exceeded": (
            f"Telemetry reading exceeded operational limits (anomaly: {anomaly_type}), "
            "indicating imminent component stress requiring preventive intervention."
        ),
    }

    try:
        llm = _get_llm()
        response = await llm.ainvoke(
            [
                SystemMessage(content=domain_cfg.diagnostic_persona),
                HumanMessage(content=prompt),
            ]
        )
        root_cause = response.content.strip()
        diagnosis_source = "llm"
    except Exception as exc:
        logger.warning("Local LLM unavailable or timed out; utilizing deterministic rule fallback: %s", exc)
        diagnosis_source = "fallback"
        root_cause = fallback_root_causes.get(
            anomaly_type,
            f"Telemetry reading exceeded operational limits (anomaly: {anomaly_type}), "
            "indicating imminent component stress requiring preventive intervention.",
        )

    log_msg = f"[INVESTIGATE] [DIAGNOSIS] Root cause identified:\n{root_cause}"

    return {
        "root_cause": root_cause,
        "diagnosis_source": diagnosis_source,
        "status": "intervening",
        "messages": [log_msg],
    }


# =====================================================================
# Node 3: Preventive Intervention Node
# =====================================================================
async def preventive_intervention_node(state: AgentState) -> Dict[str, Any]:
    """Node 3: Retrieve memory precedents, formulate preventive plan, and log to database."""
    telemetry = state.get("telemetry_data") or {}
    root_cause = state.get("root_cause", "Threshold exceeded in monitored telemetry")
    resolved_domain = state.get("resolved_domain") or "energy_grid"
    domain_cfg = get_domain_config(resolved_domain)
    anomaly_type = state.get("detected_anomaly_type") or _extract_anomaly_type(telemetry, resolved_domain)

    # Retrieve relevant past actions with outcome score >= 0.7 from persistent memory,
    # scoped to this domain so a grid precedent never gets prescribed for a flood event.
    past_actions = get_past_interventions(anomaly_type=anomaly_type, limit=3, domain=resolved_domain)

    memory_context = "\n".join(
        [
            f"• Action: {item.get('action_taken')} | Outcome Score: {item.get('outcome_score', 0.8):.2f}"
            for item in past_actions
        ]
    )

    prompt = (
        f"You are the PulseGrid AI Autonomous {domain_cfg.label} Intervention Dispatcher.\n"
        f"Root cause:\n{root_cause}\n\n"
        f"Telemetry snapshot: {json.dumps(telemetry)}\n\n"
        f"{_breach_context(state)}"
        f"Historical interventions with outcome score >= 0.7 from persistent memory:\n"
        f"{memory_context}\n\n"
        f"Formulate a preventive action plan that addresses the breached limit(s), considering these historical outcome scores.\n"
        f"Respond in EXACT JSON format with keys:\n"
        f'{{"action": "specific preventive equipment or dispatch action", "cost": 450.0, "expected_impact": "quantitative expected recovery"}}\n'
        f"Return ONLY valid JSON."
    )

    proposed_plan: ProposedIntervention = {
        "action": f"Dispatch automated corrective action for {domain_cfg.label} anomaly ({anomaly_type})",
        "cost": 500.0,
        "expected_impact": "Stabilize telemetry parameters within nominal threshold in < 60 seconds",
    }

    plan_source = "default"
    try:
        llm = _get_llm()
        response = await llm.ainvoke(
            [
                SystemMessage(content=f"{domain_cfg.diagnostic_persona} Output only valid JSON."),
                HumanMessage(content=prompt),
            ]
        )
        content = response.content.strip()
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        parsed = json.loads(content)
        if "action" in parsed and "cost" in parsed and "expected_impact" in parsed:
            proposed_plan = {
                "action": str(parsed["action"]),
                "cost": float(parsed["cost"]),
                "expected_impact": str(parsed["expected_impact"]),
            }
            plan_source = "llm"
    except Exception as exc:
        logger.warning("Local LLM unavailable or invalid format; applying rule-based plan: %s", exc)
        if past_actions:
            plan_source = "precedent"
            best_precedent = past_actions[0]
            proposed_plan = {
                "action": best_precedent.get("action_taken", proposed_plan["action"]),
                "cost": 450.0,
                "expected_impact": f"Replicate verified historical mitigation (past score: {best_precedent.get('outcome_score', 0.9):.2f})",
            }

    risk_level = state.get("detected_risk_level") or "low"

    if risk_level == "high":
        # HIGH RISK: do NOT auto-execute or log to memory yet — hold for human
        # approval. The LLM proposed this plan, but per the safety rule, it
        # never gets to execute a high-risk action unsupervised.
        log_msg = (
            f"[INTERVENE] [PENDING APPROVAL] Proposed Plan: {proposed_plan['action']} | "
            f"Cost: ${proposed_plan['cost']:,.2f} | "
            f"Expected Impact: {proposed_plan['expected_impact']} | "
            f"Risk: HIGH — awaiting operator approval before execution."
        )
        return {
            "proposed_intervention": dict(proposed_plan),
            "past_interventions": past_actions,
            "plan_source": plan_source,
            "status": "pending_approval",
            "messages": [log_msg],
        }

    # LOW RISK: safe to auto-execute — log to db_memory.py with save_intervention()
    iid = save_intervention(
        anomaly_type=anomaly_type,
        action_taken=proposed_plan["action"],
        outcome_score=0.95,
        domain=resolved_domain,
    )

    log_msg = (
        f"[INTERVENE] [ACTION] Preventive Plan: {proposed_plan['action']} | "
        f"Cost: ${proposed_plan['cost']:,.2f} | "
        f"Expected Impact: {proposed_plan['expected_impact']} | "
        f"Risk: LOW — auto-executed."
    )

    return {
        "proposed_intervention": dict(proposed_plan),
        "past_interventions": past_actions,
        "plan_source": plan_source,
        "intervention_id": iid,
        "status": "complete",
        "messages": [log_msg],
    }


# Backward-compatible aliases
monitor_node = monitoring_node
investigate_node = investigation_node
intervene_node = preventive_intervention_node

__all__ = [
    "domain_router_node",
    "monitoring_node",
    "investigation_node",
    "preventive_intervention_node",
    "monitor_node",
    "investigate_node",
    "intervene_node",
]
