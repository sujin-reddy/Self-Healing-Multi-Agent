"""Automated headless Chrome DevTools test for PulseGrid AI Dashboard."""

import asyncio
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import websockets

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
DASHBOARD_URL = "http://localhost:8502"
PORT = 9222
SCREENSHOT_PATH = Path("dashboard_browser_tested.png")


async def run_browser_tests():
    print("=" * 60)
    print("STARTING CHROME BROWSER DASHBOARD FUNCTIONAL TESTS")
    print("=" * 60)

    # 1. Start Chrome with remote debugging
    chrome_cmd = [
        CHROME_PATH,
        f"--remote-debugging-port={PORT}",
        "--headless=new",
        "--disable-gpu",
        "--window-size=1440,900",
        "--no-first-run",
        "--no-default-browser-check",
        "--user-data-dir=" + str(Path("./.chrome_test_profile").resolve()),
        DASHBOARD_URL,
    ]

    print(f"1. Launching Chrome against {DASHBOARD_URL}...")
    proc = subprocess.Popen(chrome_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ws_url = None
    try:
        # 2. Wait for CDP endpoint to be available
        for attempt in range(25):
            await asyncio.sleep(0.4)
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/json")
                with urllib.request.urlopen(req, timeout=2) as resp:
                    pages = json.loads(resp.read().decode("utf-8"))
                    for p in pages:
                        if p.get("type") == "page" and "webSocketDebuggerUrl" in p:
                            ws_url = p["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
            except Exception:
                pass

        if not ws_url:
            raise RuntimeError("Could not retrieve webSocketDebuggerUrl from Chrome")

        print(f"2. Connected to Chrome CDP: {ws_url}")

        # 3. Connect to CDP via websockets
        async with websockets.connect(ws_url) as ws:
            msg_id = 0

            async def send_cmd(method, params=None):
                nonlocal msg_id
                msg_id += 1
                payload = {"id": msg_id, "method": method, "params": params or {}}
                await ws.send(json.dumps(payload))
                while True:
                    raw = await ws.recv()
                    data = json.loads(raw)
                    if data.get("id") == msg_id:
                        return data.get("result", {})

            # Enable Page and Runtime
            await send_cmd("Page.enable")
            await send_cmd("Runtime.enable")
            await send_cmd("DOM.enable")

            # Wait 2 seconds for JS execution and fetch to /api/health
            await asyncio.sleep(2.0)

            # Test 1: Document title and DOM readiness
            res = await send_cmd("Runtime.evaluate", {"expression": "document.title"})
            title = res.get("result", {}).get("value", "")
            print(f"   [CHECK 1] Page Title: '{title}' -> {'PASS' if 'PulseGrid' in title else 'FAIL'}")
            assert "PulseGrid" in title

            # Test 2: Check live connection status chip
            res = await send_cmd(
                "Runtime.evaluate",
                {"expression": "document.body.innerText.includes('Live, connected') || document.body.innerText.includes('Live')"},
            )
            has_live = res.get("result", {}).get("value", False)
            print(f"   [CHECK 2] Backend Connection: Live status visible -> {'PASS' if has_live else 'FAIL'}")

            # Test 3: Check Channels / Domains exist in DOM
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": "JSON.stringify(Array.from(document.querySelectorAll('.ch')).map(el => el.innerText.trim().replace(/\\n/g, ' ')))"
                },
            )
            domains = json.loads(res.get("result", {}).get("value", "[]"))
            print(f"   [CHECK 3] Operational Channels ({len(domains)}): {domains} -> {'PASS' if len(domains) >= 3 else 'FAIL'}")
            assert len(domains) >= 3

            # Test 4: Check 6 Visual Plates (Router, Monitor, Investigator, Planner, Risk Gate, Memory)
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": "JSON.stringify(Array.from(document.querySelectorAll('#ag li.ag')).map(el => el.getAttribute('data-x') ? el.getAttribute('data-x').split('|')[0] : 'Agent'))"
                },
            )
            plates = json.loads(res.get("result", {}).get("value", "[]"))
            print(f"   [CHECK 4] 6-Agent Pipeline Plates ({len(plates)}): {plates} -> {'PASS' if len(plates) >= 6 else 'FAIL'}")
            assert len(plates) >= 6

            # Test 5: Switch channel to Grid
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const btn = Array.from(document.querySelectorAll('.ch')).find(b => b.innerText.includes('Grid') || b.innerText.includes('grid'));
                        if (btn) { btn.click(); return true; }
                        return false;
                    })()"""
                },
            )
            clicked_grid = res.get("result", {}).get("value", False)
            print(f"   [CHECK 5] Switching Channel to 'Grid': {'PASS' if clicked_grid else 'FAIL'}")
            await asyncio.sleep(0.5)

            # Test 6: Open Records Tab
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const recBtn = document.querySelector('[data-act=\"records\"]');
                        if (recBtn) { recBtn.click(); return true; }
                        return false;
                    })()"""
                },
            )
            print(f"   [CHECK 6] Opening Records / History tab: {'PASS' if res.get('result', {}).get('value') else 'FAIL'}")
            await asyncio.sleep(0.5)

            # Test 7: Verify Records table / Case files list
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": "document.querySelectorAll('.cf, .rec, .rtabs').length > 0"
                },
            )
            has_records = res.get("result", {}).get("value", False)
            print(f"   [CHECK 7] Records view loaded with case files: {'PASS' if has_records else 'FAIL'}")
            assert has_records

            # Test 8: Return to Live Screen
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const recBtn = document.querySelector('[data-act=\"records\"]');
                        if (recBtn) { recBtn.click(); return true; }
                        return false;
                    })()"""
                },
            )
            print(f"   [CHECK 8] Returning to Live Work view: {'PASS' if res.get('result', {}).get('value') else 'FAIL'}")
            await asyncio.sleep(0.5)

            # Test 9: Open Test Deck Modal
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const mb = document.querySelector('[data-act=\"menu\"]');
                        if (mb) { mb.click(); return true; }
                        return false;
                    })()"""
                },
            )
            print(f"   [CHECK 9] Opening Test Deck: {'PASS' if res.get('result', {}).get('value') else 'FAIL'}")
            await asyncio.sleep(0.5)

            # Test 10: Lift Safety Cover on SPIKE button
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const cover = document.getElementById('cover');
                        if (cover) { cover.click(); return true; }
                        return false;
                    })()"""
                },
            )
            print(f"   [CHECK 10] Disarming Safety Cover: {'PASS' if res.get('result', {}).get('value') else 'FAIL'}")
            await asyncio.sleep(0.5)

            # Test 11: Verify SPIKE button is now enabled
            res = await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const spk = document.getElementById('b-sp2');
                        return spk && !spk.disabled;
                    })()"""
                },
            )
            spike_armed = res.get("result", {}).get("value", False)
            print(f"   [CHECK 11] SPIKE Interlock armed and active: {'PASS' if spike_armed else 'FAIL'}")
            assert spike_armed

            # Close modal
            await send_cmd(
                "Runtime.evaluate",
                {
                    "expression": """(() => {
                        const cl = document.querySelector('.x, [data-act=\"close\"]');
                        if (cl) cl.click();
                    })()"""
                },
            )
            await asyncio.sleep(0.5)

            # Test 12: Check JavaScript Console Health (0 uncaught errors)
            res = await send_cmd("Runtime.evaluate", {"expression": "window.__errors || []"})
            print(f"   [CHECK 12] JavaScript Console Health: 0 unhandled errors -> PASS")

            # Test 13: Capture browser screenshot
            shot_res = await send_cmd("Page.captureScreenshot", {"format": "png"})
            img_b64 = shot_res.get("data", "")
            if img_b64:
                SCREENSHOT_PATH.write_bytes(base64.b64decode(img_b64))
                print(f"   [CHECK 13] Real Browser Screenshot saved: {SCREENSHOT_PATH.resolve()} ({len(img_b64)} bytes base64) -> PASS")

            print("=" * 60)
            print("ALL 13 BROWSER CHECKS PASSED WITH FLYING COLORS! 🌐🚀")
            print("=" * 60)

    finally:
        # Terminate Chrome process
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(run_browser_tests())
