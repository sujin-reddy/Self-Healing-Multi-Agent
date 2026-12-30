"""check_results.py — Read-only verification and paper metrics extractor for PulseGrid AI.

Usage:
    python check_results.py <results_folder>
    e.g. python check_results.py results/sanity
         python check_results.py results/llm_clean
         python check_results.py results/fallback_final
"""

import sys
import os
import json
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check_folder(target_dir: str):
    folder = Path(target_dir)
    if not folder.exists() or not folder.is_dir():
        print(f"ERROR: Directory '{folder}' does not exist.")
        sys.exit(1)

    events_file = folder / "events.csv"
    config_file = folder / "config.json"

    if not events_file.exists():
        print(f"ERROR: No events.csv found in '{folder}'.")
        sys.exit(1)

    df = pd.read_csv(events_file)
    cfg = {}
    if config_file.exists():
        try:
            cfg = json.loads(config_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Warning: Could not parse config.json: {e}")

    lines = []
    warnings = []

    def log(msg=""):
        lines.append(msg)

    log("=" * 60)
    log(f"PulseGrid AI — Results Analysis: {folder.name}")
    log("=" * 60)

    # 1. Completion Status
    is_finished = config_file.exists() and not cfg.get("interrupted", False)
    log(f"Finished: {'YES' if is_finished else 'NO (in-progress or interrupted)'}")
    if not is_finished:
        warnings.append("Run is incomplete or config.json is missing.")

    total_runs = len(df)
    planned_runs = cfg.get("runs_planned", total_runs)
    log(f"Runs Completed: {total_runs} / {planned_runs}")
    if "timestamp" in cfg:
        log(f"Run Timestamp: {cfg.get('timestamp')}")
    if "total_seconds" in cfg:
        log(f"Total Wall Time: {cfg.get('total_seconds'):.1f} s ({cfg.get('total_seconds') / 60:.1f} min)")
    if "model_warmup_s" in cfg and cfg["model_warmup_s"] is not None:
        log(f"Model Warm-up: {cfg.get('model_warmup_s'):.1f} s")
    if "model" in cfg and cfg["model"]:
        log(f"Model: {cfg.get('model')}")

    log("-" * 60)

    # 2. Detection Performance (Ground truth vs Detected)
    log("DETECTION ACCURACY (Simulated Benchmarks):")
    if "ground_truth_anomaly" in df.columns and "detected" in df.columns:
        # Per domain
        domains = df["domain"].unique()
        for dom in sorted(domains):
            dom_df = df[df["domain"] == dom]
            tp = int(((dom_df["ground_truth_anomaly"] == True) & (dom_df["detected"] == True)).sum())
            fp = int(((dom_df["ground_truth_anomaly"] == False) & (dom_df["detected"] == True)).sum())
            tn = int(((dom_df["ground_truth_anomaly"] == False) & (dom_df["detected"] == False)).sum())
            fn = int(((dom_df["ground_truth_anomaly"] == True) & (dom_df["detected"] == False)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            log(f"  • {dom:12}: N={len(dom_df):2} | TP={tp} FP={fp} TN={tn} FN={fn} | Prec={prec:.2f} Rec={rec:.2f} F1={f1:.2f}")

        # Overall
        tp = int(((df["ground_truth_anomaly"] == True) & (df["detected"] == True)).sum())
        fp = int(((df["ground_truth_anomaly"] == False) & (df["detected"] == True)).sum())
        tn = int(((df["ground_truth_anomaly"] == False) & (df["detected"] == False)).sum())
        fn = int(((df["ground_truth_anomaly"] == True) & (df["detected"] == False)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        log(f"  • OVERALL     : N={len(df):2} | TP={tp} FP={fp} TN={tn} FN={fn} | Prec={prec:.2f} Rec={rec:.2f} F1={f1:.2f}")
    else:
        log("  (Ground truth columns not present)")

    log("-" * 60)

    # 3. Risk and Decision Analysis
    anomalies = df[df["detected"] == True]
    log(f"ANOMALIES & RISK GATE (Detected Anomalies = {len(anomalies)} / {total_runs}):")
    if len(anomalies) > 0:
        high_risk_count = int((anomalies["risk_level"] == "high").sum())
        low_risk_count = int((anomalies["risk_level"] == "low").sum())
        log(f"  • High Risk Anomalies: {high_risk_count} ({100 * high_risk_count / len(anomalies):.1f}%)")
        log(f"  • Low Risk Anomalies : {low_risk_count} ({100 * low_risk_count / len(anomalies):.1f}%)")

        decision_counts = anomalies["decision"].value_counts().to_dict()
        dec_str = ", ".join([f"{k}: {v}" for k, v in decision_counts.items()])
        log(f"  • Decisions Breakdown: {dec_str}")
    else:
        log("  No anomalies detected.")

    log("-" * 60)

    # 4. Latency Analysis
    log("LATENCY BENCHMARKS (ms and seconds):")
    if len(df) > 0 and "latency_ms" in df.columns:
        # All runs
        all_med = df["latency_ms"].median()
        all_mean = df["latency_ms"].mean()
        all_p95 = df["latency_ms"].quantile(0.95)
        log(f"  • All Runs ({len(df)}): Median={all_med:.1f} ms | Mean={all_mean:.1f} ms | p95={all_p95:.1f} ms")

        # Anomaly runs by diagnosis source
        if len(anomalies) > 0 and "diagnosis_source" in anomalies.columns:
            for src in sorted(anomalies["diagnosis_source"].dropna().unique()):
                src_df = anomalies[anomalies["diagnosis_source"] == src]
                med_ms = src_df["latency_ms"].median()
                mean_ms = src_df["latency_ms"].mean()
                p95_ms = src_df["latency_ms"].quantile(0.95)
                max_ms = src_df["latency_ms"].max()
                pct = 100 * len(src_df) / len(anomalies)
                log(f"  • Diagnosis Source '{src}' ({len(src_df)} anomalies, {pct:.1f}%):")
                log(f"      Median: {med_ms / 1000:.2f} s ({med_ms:.1f} ms)")
                log(f"      Mean  : {mean_ms / 1000:.2f} s ({mean_ms:.1f} ms)")
                log(f"      p95   : {p95_ms / 1000:.2f} s ({p95_ms:.1f} ms)")
                log(f"      Max   : {max_ms / 1000:.2f} s ({max_ms:.1f} ms)")

                # Checks for LLM latency
                if src == "llm":
                    if med_ms > 120000:
                        warnings.append(f"LLM median latency is {med_ms/1000:.1f}s, exceeding 120s limit!")

            # Fallback rate check
            llm_count = int((anomalies["diagnosis_source"] == "llm").sum())
            llm_pct = 100 * llm_count / len(anomalies)
            log(f"  • LLM Diagnosis Coverage: {llm_pct:.1f}% ({llm_count}/{len(anomalies)})")
            if "no_llm" in cfg.get("args", {}) and not cfg["args"]["no_llm"]:
                if llm_pct < 80.0:
                    warnings.append(f"LLM coverage is {llm_pct:.1f}%, below the 80% threshold!")
    log("-" * 60)

    # 5. Real Sample Diagnoses & Actions
    log("SAMPLE OUTPUTS (Quotable Examples for Paper):")
    if len(anomalies) > 0:
        sample_rows = anomalies.dropna(subset=["root_cause", "proposed_action"]).drop_duplicates(subset=["domain"])
        if len(sample_rows) < 3:
            sample_rows = anomalies.dropna(subset=["root_cause", "proposed_action"]).head(3)
        for idx, row in sample_rows.iterrows():
            dom = row.get("domain", "unknown")
            atype = row.get("anomaly_type", "unknown")
            rc = str(row.get("root_cause", "")).strip().replace("\n", " ")
            act = str(row.get("proposed_action", "")).strip().replace("\n", " ")
            log(f"  [{dom} | {atype} | {row.get('risk_level', '')} risk]")
            log(f"    Diagnosis : \"{rc[:160]}...\"" if len(rc) > 160 else f"    Diagnosis : \"{rc}\"")
            log(f"    Action    : \"{act}\"")
    else:
        log("  No anomaly samples available.")

    log("-" * 60)

    # 6. Warnings
    log("WARNINGS:")
    if warnings:
        for w in warnings:
            log(f"  ! {w}")
    else:
        log("  none")

    log("=" * 60)

    output_text = "\n".join(lines)
    print(output_text)

    # Write to paper_numbers.txt in results directory
    out_file = folder / "paper_numbers.txt"
    out_file.write_text(output_text, encoding="utf-8")
    print(f"\n[Saved to {out_file}]")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_results.py <results_dir>")
        sys.exit(1)
    check_folder(sys.argv[1])
