"""Summarize actual logged driving without inferring a lap or road position."""
import argparse
import csv
import json
from pathlib import Path
import statistics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", default="logs/run-20261025-170351")
    parser.add_argument("--skip-probes", type=int, default=2)
    args = parser.parse_args()
    path = Path(args.run)
    rows = []
    with (path / "telemetry.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({k:float(v) for k,v in row.items()})
            except (TypeError, ValueError):
                continue  # An active writer can leave its last line incomplete.
    rows = rows[args.skip_probes:]
    if not rows:
        raise SystemExit("No driving rows yet")
    summary = {
        "logged_driving_frames":len(rows),
        "known_protocol_probe_frames_excluded":args.skip_probes,
        "elapsed_seconds_in_latest_row":rows[-1]["seconds"],
        "mean_speed_mph":statistics.fmean(r["speed_mph"] for r in rows),
        "last_speed_mph":rows[-1]["speed_mph"],
        "median_inference_ms":statistics.median(r["inference_ms"] for r in rows),
        "steering_range":[min(r["steering"] for r in rows),max(r["steering"] for r in rows)],
        "lap_verified":False,
        "note":"Elapsed time and motion do not establish road position or a completed lap."
    }
    verified = path / "lap-verification.json"
    if verified.exists():
        observation = json.loads(verified.read_text())
        summary["lap_verified"] = observation.get("lap_verified", False)
        summary["verification_source"] = observation.get("verification_source")
    (path / "telemetry-review.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
