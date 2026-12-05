#!/usr/bin/env python3
"""Extract raw landmarks for videos absent from the corrected v2 sample.

Outputs are versioned and resumable. Existing corrected landmarks and verified
raw v4 outputs are skipped. Source videos are read only.
"""
import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def valid_npz(path, video):
    try:
        with np.load(path, allow_pickle=False) as data:
            return (len(data["timestamps_ms"]) > 0
                    and Path(str(data["source_video"])).resolve() == video.resolve())
    except (OSError, ValueError, KeyError):
        return False


def extract(video, raw_root):
    output = raw_root / video.parent.name / f"{video.stem}_landmarks.npz"
    if output.exists():
        if not valid_npz(output, video):
            return {"gloss": video.parent.name, "video": video.stem,
                    "status": "invalid_existing", "error": str(output)}
        return {"gloss": video.parent.name, "video": video.stem,
                "status": "existing_verified", "error": ""}
    command = [sys.executable, "scripts/extract_landmarks.py", "--video", str(video),
               "--landmark-root", str(raw_root), "--no-overlay"]
    run = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    status = "created" if run.returncode == 0 and valid_npz(output, video) else "failed"
    return {"gloss": video.parent.name, "video": video.stem, "status": status,
            "error": "" if status == "created" else run.stdout[-3000:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/raw"))
    parser.add_argument("--corrected-root", type=Path, default=Path("data/landmarks_v2_corrected"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/landmarks_v4_full_raw"))
    parser.add_argument("--report", type=Path,
                        default=Path("data/quality_reports/v4_full_extraction.csv"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    videos = sorted(args.dataset_root.glob("*/*.mp4"))
    missing = [video for video in videos if not
               (args.corrected_root / video.parent.name / f"{video.stem}_landmarks.npz").exists()]
    print(f"Source videos: {len(videos)}; already corrected: {len(videos)-len(missing)}; to extract: {len(missing)}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract, video, args.raw_root): video for video in missing}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            if row["status"] in ("failed", "invalid_existing"):
                print("ERROR", row["gloss"], row["video"], row["error"][-500:], flush=True)
            elif len(rows) % 20 == 0 or len(rows) == len(missing):
                print(f"Completed {len(rows)}/{len(missing)}", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("gloss", "video", "status", "error"))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["gloss"], row["video"])))
    failures = sum(row["status"] in ("failed", "invalid_existing") for row in rows)
    print(f"Finished: {len(rows)-failures} usable, {failures} failed", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
