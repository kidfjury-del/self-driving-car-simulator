"""Download the two original Udacity artifacts and bootstrap a project-only venv."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
ARTIFACTS = [
    ("term1-simulator-windows.zip", "https://s3-us-west-1.amazonaws.com/udacity-selfdrivingcar/Term1-Sim/term1-simulator-windows.zip", "simulator"),
    ("udacity-data.zip", "https://d17h27t6h515a5.cloudfront.net/topher/2016/December/584f6edd_data/data.zip", "data"),
]

def main():
    for folder in ["downloads", "data", "simulator", "models", "logs", "reference"]:
        (ROOT / folder).mkdir(exist_ok=True)
    manifest = []
    for name, url, target in ARTIFACTS:
        dest = ROOT / "downloads" / name
        if not dest.exists():
            print(f"Downloading {url}", flush=True)
            partial = dest.with_suffix(".partial")
            urllib.request.urlretrieve(url, partial)
            partial.replace(dest)
        with zipfile.ZipFile(dest) as z:
            base = (ROOT / target).resolve()
            for member in z.infolist():
                resolved = (base / member.filename).resolve()
                if not resolved.is_relative_to(base):
                    raise ValueError(f"Unsafe ZIP entry: {member.filename}")
            if target == "simulator" and (base / "beta_simulator_windows/beta_simulator.exe").exists():
                pass
            elif target == "data" and len(list((base / "data/IMG").glob("*.jpg"))) >= 24108:
                pass
            else:
                print(f"Extracting {name}", flush=True); z.extractall(base)
        manifest.append({"filename":name, "url":url, "size":dest.stat().st_size, "sha256":hashlib.file_digest(dest.open("rb"), "sha256").hexdigest()})
    (ROOT / "reference/downloads.json").write_text(json.dumps(manifest, indent=2))
    python = ROOT / ".venv/Scripts/python.exe"
    if not python.exists(): subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
    subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-cache-dir", "-r", str(ROOT / "requirements.txt")], check=True)
    with (ROOT / "requirements-lock.txt").open("w") as f:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=f, check=True)
    print("Setup complete. Run Train.cmd, then Drive.cmd.")

if __name__ == "__main__": main()
