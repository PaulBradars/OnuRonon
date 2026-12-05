#!/usr/bin/env python3
"""Create versioned, pose-aware hand identity tracks from legacy landmark files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.hand_identity import correct_sequence


def process(path, output, settings=None):
    with np.load(path, allow_pickle=False) as loaded:
        original = {key: loaded[key] for key in loaded.files}
    fixed = correct_sequence(original, **(settings or {}))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with np.load(output, allow_pickle=False) as stored:
            if set(stored.files) != set(fixed) or any(
                not np.array_equal(stored[key], value, equal_nan=True) if value.dtype.kind in "fc"
                else not np.array_equal(stored[key], value)
                for key, value in fixed.items()
            ):
                raise ValueError(f"Existing corrected landmarks differ: {output}")
        status = "existing_verified"
    else:
        np.savez_compressed(output, **fixed)
        status = "created"
    row = {"gloss": path.parent.name, "video": path.stem.removesuffix("_landmarks"),
           "frames": len(original["timestamps_ms"]), "changed_frames": int(fixed["hand_identity_changed"].sum()),
           "ambiguous_frames": int(fixed["hand_identity_ambiguous"].sum()), "status": status}
    for side, wrist in (("left", 15), ("right", 16)):
        pose = original["pose_normalized"][:, wrist, :2]
        for label, data in (("raw", original), ("corrected", fixed)):
            hand = data[f"{side}_hand_normalized"][:, 0, :2]
            valid = data[f"{side}_hand_valid"] & original["pose_valid"] & np.isfinite(pose).all(axis=1)
            diff = np.linalg.norm(hand[valid] - pose[valid], axis=1)
            row[f"{side}_{label}_pose_wrist_median"] = float(np.median(diff)) if len(diff) else None
            row[f"{side}_{label}_pose_wrist_p95"] = float(np.percentile(diff, 95)) if len(diff) else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, default=Path("data/landmarks_v2_corrected"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/hand_identity_v2"))
    parser.add_argument("--config", type=Path, default=Path("configs/reconstruction_v2.json"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))["identity"]
    roots = args.input_root or [Path("data/landmarks"), Path("data/landmarks_v2_eval")]
    rows = []
    seen = set()
    for root in roots:
        for path in sorted(root.glob("*/*_landmarks.npz")):
            key = (path.parent.name, path.name)
            if key in seen:
                continue
            seen.add(key)
            output = args.output_root / path.parent.name / path.name
            try:
                row = process(path, output, settings)
                row["error"] = ""
                print(row["status"].upper(), path, "changed", row["changed_frames"])
            except (OSError, ValueError, KeyError) as exc:
                row = {"gloss": path.parent.name, "video": path.stem, "error": str(exc)}
                print("ERROR", path, exc)
            rows.append(row)
    args.report_root.mkdir(parents=True, exist_ok=True)
    (args.report_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
