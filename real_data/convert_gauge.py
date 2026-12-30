"""convert_gauge.py — Converts USGS RDB gauge data to metric water_real.csv for PulseGrid AI.

Conversions:
  1 ft = 0.3048 m
  1 cfs = 0.0283168 m3/s

Columns produced:
  timestamp, river_level_m, flow_rate_m3s
"""

import sys
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

raw_path = Path("real_data/raw/usgs_01646500_raw.rdb")
out_path = Path("real_data/water_real.csv")

if not raw_path.exists():
    print(f"ERROR: Raw file {raw_path} not found.")
    sys.exit(1)

# Parse RDB format (skip comment lines starting with #)
lines = [l for l in raw_path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
if len(lines) < 3:
    print("ERROR: Incomplete RDB data.")
    sys.exit(1)

header = lines[0].split("\t")
# line 1 is format descriptor (e.g. 5s, 15s), data starts from index 2
data_lines = [l.split("\t") for l in lines[2:] if l.strip()]

df_raw = pd.DataFrame(data_lines, columns=header)
print(f"Total raw rows read: {len(df_raw)}")

# Identify columns
# 00060 is discharge (cfs), 00065 is gage height (ft)
flow_col = [c for c in header if "00060" in c and not c.endswith("_cd")][0]
stage_col = [c for c in header if "00065" in c and not c.endswith("_cd")][0]

df_clean = pd.DataFrame()
df_clean["timestamp"] = df_raw["datetime"]
df_clean["river_level_m"] = pd.to_numeric(df_raw[stage_col], errors="coerce") * 0.3048
df_clean["flow_rate_m3s"] = pd.to_numeric(df_raw[flow_col], errors="coerce") * 0.0283168

# Drop missing values
before_len = len(df_clean)
df_clean = df_clean.dropna().reset_index(drop=True)
dropped = before_len - len(df_clean)

print(f"Rows dropped due to missing values: {dropped}")
print(f"Final valid rows: {len(df_clean)}")

print("\n--- Summary Statistics of Converted Metric Data ---")
for col in ["river_level_m", "flow_rate_m3s"]:
    s = df_clean[col]
    print(f"{col:15}: min={s.min():.2f}, median={s.median():.2f}, max={s.max():.2f}")

# Round to 2 decimal places
df_clean["river_level_m"] = df_clean["river_level_m"].round(2)
df_clean["flow_rate_m3s"] = df_clean["flow_rate_m3s"].round(2)

df_clean.to_csv(out_path, index=False)
print(f"\nSaved metric dataset to {out_path} ({len(df_clean)} rows)")
