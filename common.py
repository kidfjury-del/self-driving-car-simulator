"""The same camera preprocessing is used for recording data and live inference."""
from pathlib import Path
import csv
import cv2
import numpy as np

def preprocess(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 100:
        raise ValueError(f"Expected a full RGB camera frame, got {rgb.shape}")
    return cv2.cvtColor(cv2.resize(rgb[60:-25], (200, 66), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2YUV)

def load_rows(log):
    log = Path(log).resolve()
    rows = []
    with log.open(newline="", encoding="utf-8-sig") as f:
        for line in csv.reader(f):
            if len(line) < 4 or line[3].strip().lower() == "steering":
                continue
            paths = []
            for value in line[:3]:
                name = value.strip().replace("\\", "/").split("/")[-1]
                candidates = [log.parent / "IMG" / name, log.parent / value.strip()]
                path = next((p for p in candidates if p.is_file()), None)
                if path is None:
                    raise FileNotFoundError(f"Missing camera image {name} from {log}")
                paths.append(path)
            angle = float(line[3])
            if not np.isfinite(angle) or abs(angle) > 1:
                raise ValueError(f"Invalid steering label: {angle}")
            rows.append((paths, angle))
    if len(rows) < 100:
        raise ValueError("At least 100 recorded driving rows are required")
    return rows
