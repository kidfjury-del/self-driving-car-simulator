"""Reuse a running local bridge and simulator, or launch them for interactive use."""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    try:
        with urllib.request.urlopen("http://127.0.0.1:4567/health", timeout=2) as r:
            status = json.load(r)
    except (OSError, ValueError):
        status = None
    processes = subprocess.run(["tasklist", "/FI", "IMAGENAME eq beta_simulator.exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=True).stdout
    if "beta_simulator.exe" not in processes:
        exe = ROOT / "simulator/beta_simulator_windows/beta_simulator.exe"
        subprocess.Popen([str(exe), "-screen-fullscreen", "0", "-screen-width", "960", "-screen-height", "600"], cwd=exe.parent)
    if status is not None:
        print(f"Local driving server is already running: {status['model']} at {status['target_speed']} mph.")
        print("Select lake track / Autonomous Mode in the simulator.")
        if len(sys.argv)>1:
            print("To change speed or model, stop the existing server before launching again.")
        return
    raise SystemExit(subprocess.call([str(ROOT / ".venv/Scripts/python.exe"), "-u", str(ROOT / "drive.py"), str(ROOT / "models/model.keras"), "--speed", "9", "--record", *sys.argv[1:]], cwd=ROOT))

if __name__ == "__main__": main()
