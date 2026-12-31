# HGAP

> Note: "pulsegrid" in file and variable names is the project's earlier working name.

Autonomous monitoring and self-healing for critical infrastructure. One LangGraph pipeline
handles any registered domain (energy grid, data center, water/environment):

**Route domain → Detect anomaly → Diagnose root cause (Qwen 2.5) → Propose action → Risk Gate → Execute / await approval → Learn**

## Setup

```bash
pip install -r requirements.txt
ollama pull qwen2.5          # local LLM; without it the app uses a deterministic fallback
python -m uvicorn pulsegrid_api:app --port 8502
```

If Ollama is not running the app still works: diagnoses/plans fall back to rule-based text
and the Metrics tab reports the LLM-fallback rate. Force this with `PULSEGRID_DISABLE_LLM=1`.

## How it works

| Stage | Where | Notes |
|---|---|---|
| Domain router | `nodes.domain_router_node` | explicit tag → alias match → LLM classification → default |
| Detect | `nodes.monitoring_node` | thresholds per domain from `domain_config.py` |
| Diagnose / plan | `nodes.investigation_node`, `preventive_intervention_node` | domain persona prompt + domain-scoped memory precedents |
| Risk Gate | inside the intervention node | high-risk anomaly types pause for operator Approve/Reject; low-risk auto-execute |
| Memory | `db_memory.py` (SQLite) | approved actions saved as precedents (score 0.95); rejections kept for audit (0.2, never retrieved) |
| Metrics | `metrics.py` | every run logged: latency, risk, decision, operator time, LLM vs fallback |

The LLM never gates safety: risk level comes from `domain_config.py`, not from the model.

## Dashboard

- **Live Console:** domain selector, live stream, one-shot run (spike all metrics or just one), Approve/Reject.
- **Data source → CSV replay:** upload a real telemetry CSV; columns are auto-mapped to the domain's metric names (or map manually). Units must match `domain_config.py`. See `sample_data/` (synthetic demo files showing the format).
- **Metrics & Audit:** per-domain KPIs, recent events, raw DB tables.

## Add a new domain

Add one `DomainConfig` entry to `DOMAIN_REGISTRY` in `domain_config.py`: aliases, per-metric threshold rules
(`value`, `op`, `label`, `unit`, `anomaly_type`, `risk_level`) and simulation ranges. No other file changes.
Optionally add fallback root-cause text for its anomaly types in `nodes.py`.

## Experiments (for the paper)

```bash
python run_experiment.py --n 20 --seed 42 --no-llm          # deterministic fallback only (fast: seconds)
python run_experiment.py --n 3  --seed 42 --out results/llm # live Qwen (slow on CPU: see below)
python run_experiment.py --replay your_data.csv --domain water_env --no-llm
```

Writes into `--out` (default `results/`), using an isolated database (your dashboard data is untouched):
`events.csv` (one row per run, incl. diagnosis/action text), `summary_by_scenario.csv`,
`summary_by_domain.csv`, `summary_latency_by_source.csv` (llm vs fallback latency), `config.json`.

**Running with the LLM (important):**
- Detection is threshold-based and never uses the LLM, so detection precision/recall are identical with or
  without it. The LLM only changes the diagnosis/plan text and the latency. A small LLM run (`--n 3`) is
  enough to characterise latency and LLM-vs-fallback behaviour; use `--no-llm` with a large `--n` for detection stats.
- On a CPU-only machine (`ollama ps` shows `100% CPU`) each anomaly needs two LLM calls and can take ~30-120 s. Estimate runtime
  as (number of anomaly runs) x (2 calls) x (seconds per call). Try `--model qwen2.5:3b` for a faster, smaller Qwen 2.5.
- The runner warms the model up first (cold start is reported separately as `model_warmup_s`), prints one line per run,
  abandons any LLM call longer than `--llm-timeout` seconds (default 180) and uses the fallback, writes every run to
  `events.csv` immediately, and saves partial results if you press Ctrl+C. On Windows it also keeps the PC awake.
- Before a timed run: plug in power, close heavy apps, set Sleep to "Never", and check `ollama ps` is empty.
- In the paper report **median and p95** latency (not the mean) and state the hardware (CPU/RAM, CPU-only).

## Tests

```bash
python test_workflow.py     # pipeline: nominal, high-risk (held), low-risk (auto)
python test_extras.py       # simulator, CSV replay, operator decisions, metrics, experiment runner
```

## Limitations

- Detection is threshold-based; precision/recall on simulated data only confirm the pipeline is wired correctly (ground truth is the simulator's own injection).
- "Executing" an action records it; there are no real actuator integrations (MQTT/REST) yet.
- Thresholds and risk classes are illustrative defaults, not calibrated for a specific site.
- Outcome scores for approved actions are fixed at 0.95; no measured outcome feedback yet.
