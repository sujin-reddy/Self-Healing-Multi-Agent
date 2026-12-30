# PulseGrid UI: how to run it

## 1. Copy two files into your PulseGrid project folder
The folder that already has `main.py`, `nodes.py`, `db_memory.py`:
- `pulsegrid_api.py`
- `pulsegrid_ui.html`

Nothing of yours is changed or replaced.

## 2. Start it (PowerShell, from that folder)
```powershell
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
.\.venv\Scripts\python.exe -m uvicorn pulsegrid_api:app --port 8000
```
Open http://localhost:8000. Ollama must be running with `qwen2.5` for AI text.
The crest should say **Live, connected**. If it says "Preview, sample data", the server could not load `main.app_graph`. Read the message printed in PowerShell.

## 3. What is real in live mode
- Plates light up when each LangGraph step really finishes (about 42 s for the AI steps on your laptop).
- Diagnosis, action, cost, risk and AI or rule text all come from your pipeline.
- Approve saves the fix with `db_memory.save_intervention` at score 0.95. Reject saves `[REJECTED] ...` at 0.2.
- Case files live in `ui_cases.json` next to the server. Your `interventions.db` and `results\` are not touched.

## 4. What is NOT real (be honest in the paper)
- The curve on the graph is a display shape that ends at the real reading. It is not stored sensor history.
- The server does not write to your `pipeline_events` table, so your Metrics numbers and `check_results.py` are unchanged.
- Only the 3 domains (`water_env`, `energy_grid`, `datacenter`) are mapped in live mode.

## 5. Tested and not tested
Tested: a real browser against this server and a stand-in pipeline with the same shape as yours (router, monitor, investigate, intervene), using your real `state.py` and `db_memory.py`.
NOT tested: your real `main.py`, `nodes.py`, `domain_config.py` and Ollama. The server assumes:
- `main.app_graph` exists and has the 4 nodes (names contain rout, monit, invest, interven).
- `domain_config.get_domain_config(domain).metric_thresholds` is a dict with `op`, `value` and optional `secondary_value`.
- High risk ends with `status == "pending_approval"`. If your state also has `risk_level`, `anomaly_type`, `diagnosis_source`, they are used. If not, safe defaults apply.

If anything fails, copy the text printed in PowerShell and send it to me.

## 6. Other things in the page
- **Fonts are inside the file.** No internet is needed, so it looks the same on an offline exhibition laptop.
- **Alerts (Test deck, Options):** when a new Act now arrives it plays a short two-tone sound, vibrates on phones, shows a desktop notice if the tab is hidden, and puts the count in the tab title, for example `(2) Act now`. Off by default. Browsers only allow sound after you click, so switch it on once per visit. I could not listen to the sound myself, so please check it on your computer.
- **Light theme (Test deck, Options):** cream screens for daylight and printing. **Print this case** on a case page always prints in the light style.
- **Records**: case files (search, filter, print one case), Numbers (this session plus your real experiment results), Replay (real Potomac data).
- **Test deck**: guarded spike switch, normal reading, set a reading, speed, AI writer on or off, Exhibition mode.
- **Exhibition mode**: bigger screen that runs the demo by itself. Tap or press any key to take over.
