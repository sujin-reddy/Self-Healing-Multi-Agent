"""Reproducible experiment runner for PulseGrid AI.

Runs simulated scenarios (nominal / single-metric anomaly / compound anomaly) for
every registered domain — or replays a real CSV — through the full pipeline in an
isolated database, then writes CSV results + prints summary tables.

Examples:
    python run_experiment.py --n 20 --seed 42                 # simulated, all domains
    python run_experiment.py --n 5 --no-llm                   # fast, deterministic fallback only
    python run_experiment.py --replay sample_data/water_env_sample.csv --domain water_env
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path


def _keep_awake(on: bool) -> None:
    """Windows only: stop the PC sleeping mid-run (sleep time would be counted as latency)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:
        pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=10, help="runs per scenario per domain (simulated mode)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--operator", choices=["approve", "reject", "alternate", "none"], default="approve",
                   help="simulated operator policy for high-risk actions ('none' leaves them pending)")
    p.add_argument("--no-llm", action="store_true", help="force the deterministic fallback (no Ollama calls)")
    p.add_argument("--out", default="results", help="output directory")
    p.add_argument("--replay", help="CSV file to replay instead of simulating")
    p.add_argument("--domain", help="domain id to run or for --replay (e.g. water_env, dam_flood)")
    p.add_argument("--limit", type=int, default=0, help="max rows to replay (0 = all)")
    p.add_argument("--llm-timeout", type=float, default=None,
                   help="seconds before an LLM call is abandoned and the fallback is used (default 180)")
    p.add_argument("--model", default=None, help="Ollama model tag (default qwen2.5), e.g. qwen2.5:3b for faster CPU runs")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Isolate the experiment DB BEFORE importing pulsegrid modules (DB path is read at import).
    db_file = out / "experiment.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db_file) + suffix).unlink(missing_ok=True)
    os.environ["PULSEGRID_DB"] = str(db_file.resolve())
    if args.no_llm:
        os.environ["PULSEGRID_DISABLE_LLM"] = "1"
    if args.llm_timeout is not None:
        os.environ["PULSEGRID_LLM_TIMEOUT"] = str(args.llm_timeout)
    if args.model:
        os.environ["PULSEGRID_MODEL"] = args.model

    import pandas as pd

    from db_memory import init_db
    from domain_config import DOMAIN_REGISTRY
    from main import run_pipeline
    from nodes import PROMPT_VERSION
    from metrics import get_domain_summary
    from operator_actions import resolve_pending
    from replay import auto_column_map, iter_telemetry
    from simulator import generate_domain_telemetry

    init_db()
    random.seed(args.seed)

    # ---- Build the work list: (domain, scenario, telemetry, ground_truth) ----
    work = []
    if args.replay:
        if not args.domain or args.domain not in DOMAIN_REGISTRY:
            print(f"--replay needs --domain, one of: {', '.join(DOMAIN_REGISTRY)}", file=sys.stderr)
            return 2
        df = pd.read_csv(args.replay)
        cmap = auto_column_map(list(df.columns), args.domain)
        if all(v == "(none)" for v in cmap.values()):
            print(f"No CSV columns match {args.domain} metrics: {list(DOMAIN_REGISTRY[args.domain].metric_thresholds)}", file=sys.stderr)
            return 2
        for payload in iter_telemetry(df, args.domain, cmap):
            work.append((args.domain, "replay", payload, None))
        if args.limit:
            work = work[: args.limit]
    else:
        target_domains = {args.domain: DOMAIN_REGISTRY[args.domain]} if args.domain and args.domain in DOMAIN_REGISTRY else DOMAIN_REGISTRY
        for domain_id, cfg in target_domains.items():
            scenarios = [("nominal", dict(spike=False))]
            scenarios += [(f"single:{m}", dict(spike=True, spike_metrics=[m])) for m in cfg.metric_thresholds]
            scenarios += [("compound", dict(spike=True))]
            for name, kwargs in scenarios:
                for _ in range(args.n):
                    work.append((domain_id, name, generate_domain_telemetry(domain_id, **kwargs), kwargs["spike"]))
        random.shuffle(work)  # interleave so memory/precedent effects aren't ordered by scenario

    llm_on = not args.no_llm
    print(f"Running {len(work)} pipeline executions (LLM {'DISABLED' if not llm_on else 'enabled — needs Ollama'}) ...")

    # ---- Keep Windows awake: sleep/hibernate inflates wall-clock latency by hours ----
    _keep_awake(True)

    # ---- Warm-up: load the model once so cold-start is NOT counted in run latencies ----
    model_load_s = None
    if llm_on:
        from nodes import _get_llm
        print("Warming up the model (first load can take a minute on CPU) ...")
        tw = time.perf_counter()
        try:
            _get_llm().invoke("Reply with the single word: ready")
            model_load_s = round(time.perf_counter() - tw, 1)
            print(f"  model ready in {model_load_s}s")
        except Exception as exc:
            print(f"  WARNING: LLM warm-up failed ({type(exc).__name__}: {exc}). "
                  "Runs will use the deterministic fallback.", file=sys.stderr)

    fields = ["run", "domain", "scenario", "ground_truth_anomaly", "detected", "anomaly_type", "risk_level",
              "decision", "diagnosis_source", "plan_source", "latency_ms", "root_cause", "proposed_action",
              "breached_metrics", "reflex_action", "reflex_time_ms", "telemetry"]
    events_path = out / "events.csv"
    t_start = time.perf_counter()
    rows = []
    toggle = 0
    interrupted = False
    try:
        with open(events_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for i, (domain_id, scenario, telemetry, truth) in enumerate(work, 1):
                t0 = time.perf_counter()
                res = run_pipeline(telemetry, ground_truth=truth)
                wall_ms = (time.perf_counter() - t0) * 1000
                decision = "none"
                if res.get("anomaly_detected"):
                    decision = "auto_executed"
                    if res.get("status") == "pending_approval":
                        if args.operator == "none":
                            decision = "pending"
                        else:
                            choice = args.operator
                            if choice == "alternate":
                                choice = "approve" if toggle % 2 == 0 else "reject"
                                toggle += 1
                            resolve_pending(res, "approved" if choice == "approve" else "rejected")
                            decision = "approved" if choice == "approve" else "rejected"
                row = {
                    "run": i, "domain": domain_id, "scenario": scenario,
                    "ground_truth_anomaly": truth, "detected": bool(res.get("anomaly_detected")),
                    "anomaly_type": res.get("detected_anomaly_type", ""), "risk_level": res.get("detected_risk_level", ""),
                    "decision": decision, "diagnosis_source": res.get("diagnosis_source", ""),
                    "plan_source": res.get("plan_source", ""), "latency_ms": round(wall_ms, 1),
                    "root_cause": " ".join(str(res.get("root_cause", "")).split())[:300],
                    "proposed_action": " ".join(str((res.get("proposed_intervention") or {}).get("action", "")).split())[:300],
                    "breached_metrics": ";".join(res.get("breached_metrics") or []),
                    "reflex_action": res.get("reflex_action", ""),
                    "reflex_time_ms": res.get("reflex_time_ms", 0.0) if res.get("reflex_action") else "",
                    "telemetry": json.dumps(telemetry.get("metrics", {}), sort_keys=True),
                }
                if res.get("reflex_decision") == "reflex_executed":
                    row["decision"] = "reflex_executed"
                rows.append(row)
                writer.writerow(row)
                fh.flush()  # every finished run is on disk immediately
                if llm_on or i % 25 == 0 or i == len(work):
                    print(f"  [{i}/{len(work)}] {domain_id:<11} {scenario:<26} detected={row['detected']!s:<5} "
                          f"src={row['diagnosis_source'] or '-':<8} {wall_ms/1000:6.1f}s  (elapsed {time.perf_counter() - t_start:.0f}s)")
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nInterrupted after {len(rows)}/{len(work)} runs — saving partial results.", file=sys.stderr)
    finally:
        _keep_awake(False)

    if not rows:
        print("No runs completed.", file=sys.stderr)
        return 1
    ev = pd.DataFrame(rows)

    # ---- Summaries ----
    def by_scenario(g):
        det = g[g["detected"]]
        return pd.Series({
            "n": len(g),
            "detected_pct": round(100 * g["detected"].mean(), 1),
            "high_risk_pct_of_detected": round(100 * (det["risk_level"] == "high").mean(), 1) if len(det) else None,
            "auto_exec_pct_of_detected": round(100 * (det["decision"] == "auto_executed").mean(), 1) if len(det) else None,
            "avg_latency_ms": round(g["latency_ms"].mean(), 1),
            "median_latency_ms": round(g["latency_ms"].median(), 1),
            "p95_latency_ms": round(g["latency_ms"].quantile(0.95), 1),
        })

    summary_sc = ev.groupby(["domain", "scenario"]).apply(by_scenario, include_groups=False).reset_index()
    summary_sc["n"] = summary_sc["n"].astype(int)
    summary_sc.to_csv(out / "summary_by_scenario.csv", index=False)
    summary_dom = pd.DataFrame(get_domain_summary())
    summary_dom.to_csv(out / "summary_by_domain.csv", index=False)

    # Latency of anomaly runs split by where the diagnosis came from (llm vs fallback) — the key LLM-cost table.
    det = ev[ev["detected"]]
    if len(det):
        lat_src = det.groupby("diagnosis_source")["latency_ms"].agg(
            n="count", median_ms="median", mean_ms="mean",
            p95_ms=lambda x: x.quantile(0.95), max_ms="max",
        ).round(1).reset_index()
        lat_src.to_csv(out / "summary_latency_by_source.csv", index=False)
    else:
        lat_src = pd.DataFrame()

    (out / "config.json").write_text(json.dumps({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "args": vars(args), "runs_planned": len(work), "runs_completed": len(rows), "interrupted": interrupted,
        "model": os.environ.get("PULSEGRID_MODEL") or ("qwen2.5" if llm_on else None),
        "prompt_version": PROMPT_VERSION,
        "llm_timeout_s": float(os.environ.get("PULSEGRID_LLM_TIMEOUT", "180")) if llm_on else None,
        "model_warmup_s": model_load_s,
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "llm_fallback_pct_of_anomalies": (
            round(100 * (det["diagnosis_source"] == "fallback").mean(), 1) if len(det) else None
        ),
    }, indent=2))

    print("\n=== Summary by domain / scenario ===")
    print(summary_sc.to_string(index=False))
    if len(lat_src):
        print("\n=== Latency of anomaly runs by diagnosis source ===")
        print(lat_src.to_string(index=False))
    print("\n=== Summary by domain (metrics log) ===")
    print(summary_dom.to_string(index=False))
    print(f"\nWrote: {out/'events.csv'}, {out/'summary_by_scenario.csv'}, {out/'summary_by_domain.csv'}, {out/'summary_latency_by_source.csv'}, {out/'config.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
