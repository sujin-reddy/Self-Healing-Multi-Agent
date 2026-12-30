param(
    [switch]$NoLlm
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot"

if ($NoLlm) {
    $env:PULSEGRID_DISABLE_LLM = "1"
}

Write-Host "Starting PulseGrid v2 Updated (FastAPI Web Dashboard) on http://localhost:8502 ..."
.\.venv\Scripts\python.exe -m uvicorn pulsegrid_api:app --host 0.0.0.0 --port 8502
