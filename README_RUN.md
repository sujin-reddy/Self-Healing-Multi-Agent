# PulseGrid v2 Updated (`pulsegrid_v2_updated`)

Standalone copy of the updated 5-domain PulseGrid project (`pulsegrid_env`), using its own `.venv`, `interventions.db`, `ui_cases.json`, and `results\` folder.

## Domains (5)
- `energy_grid`
- `datacenter`
- `water_env`
- `seismic_gas`
- `dam_flood`

## LLM vs Rule-Text Switch
- **Instant Rule-Text mode:** `$env:PULSEGRID_DISABLE_LLM = "1"` (or `.\run_dashboard.ps1 -NoLlm`)
- **Real Qwen 2.5 AI mode:** `Remove-Item Env:PULSEGRID_DISABLE_LLM -ErrorAction SilentlyContinue` (or `.\run_dashboard.ps1`)
- **Reflex Layer (v2 only):** `$env:PULSEGRID_REFLEX = "on"` (OFF by default)

## Start Dashboard (Port 8502)
```powershell
cd "C:\Users\sujin\.gemini\antigravity-ide\scratch\pulsegrid_v2_updated"
.\run_dashboard.ps1          # with local Qwen 2.5 LLM
# OR fast rule-based mode:
.\run_dashboard.ps1 -NoLlm
```
Open: http://localhost:8502

## Run Tests & Experiments (No LLM)
```powershell
$env:PULSEGRID_DISABLE_LLM = "1"
.\.venv\Scripts\python.exe test_extras.py
.\.venv\Scripts\python.exe -u run_experiment.py --n 20 --seed 42 --no-llm --out results\check_nollm
.\.venv\Scripts\python.exe check_results.py results\check_nollm
```

## Short LLM Run (`--n 1`)
```powershell
Remove-Item Env:PULSEGRID_DISABLE_LLM -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -u run_experiment.py --n 1 --seed 42 --out results\check_llm_n1
```
