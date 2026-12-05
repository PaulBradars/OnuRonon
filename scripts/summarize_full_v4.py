#!/usr/bin/env python3
"""Audit dataset-wide v4 stage coverage and wrist continuity."""
import csv
import json
from pathlib import Path

import numpy as np


def keys(root, suffix):
    return {(path.parent.name, path.name.removesuffix(suffix))
            for path in Path(root).glob(f"*/*{suffix}")}


def main():
    raw = {(path.parent.name, path.stem) for path in Path("dataset/raw").glob("*/*.mp4")}
    corrected = (keys("data/landmarks_v2_corrected", "_landmarks.npz") |
                 keys("data/landmarks_v4_full_corrected", "_landmarks.npz"))
    motion = (keys("data/processed/motion_v2_corrected", "_motion_v2.npz") |
              keys("data/processed/motion_v4_full", "_motion_v2.npz"))
    orientation = keys("data/processed/hand_orientation_v4_full", "_hand_orientation_v2.npz")
    hands = keys("data/processed/hand_retarget_v4_full", "_hand_retarget_v2.npz")
    previews = {
        (path.parent.parent.name, path.parent.name)
        for path in Path("frontend/public/previews_image_aligned_v4").glob("*/*/motion.json")}
    output = Path("data/quality_reports/v4_full_summary")
    output.mkdir(parents=True, exist_ok=True)
    retarget_report = Path("data/quality_reports/hand_retarget_v4_full/results.json")
    retarget_rows = json.loads(retarget_report.read_text(encoding="utf-8")) if retarget_report.exists() else []
    retarget_by_key = {(row["gloss"], row["video"]): row for row in retarget_rows
                       if "gloss" in row and "video" in row}
    rows = []
    for gloss, video in sorted(raw):
        key = (gloss, video)
        row = {"gloss": gloss, "video": video,
               "corrected": key in corrected, "motion": key in motion,
               "orientation": key in orientation, "hands": key in hands,
               "preview": key in previews}
        if key in hands:
            hand = Path("data/processed/hand_retarget_v4_full") / gloss / f"{video}_hand_retarget_v2.npz"
            with np.load(hand, allow_pickle=False) as data:
                row["frames"] = len(data["timestamps_ms"])
                for side in ("left", "right"):
                    row[f"{side}_wrist_rate"] = round(float(np.mean(data[f"{side}_valid"])), 4)
                    row[f"{side}_finger_rate"] = round(float(np.mean(data[f"{side}_finger_valid"])), 4)
        retarget_row = retarget_by_key.get(key, {})
        for side in ("left", "right"):
            row[f"{side}_jumps_over_60"] = retarget_row.get(f"{side}_wrist_rotation_jumps_over_60_deg", 0)
        row["review_flag"] = bool(row["left_jumps_over_60"] or row["right_jumps_over_60"]
                                  or (row["hands"] and
                                      (row["left_wrist_rate"] < 0.6 or row["right_wrist_rate"] < 0.6)))
        rows.append(row)
    with (output / "recordings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "review_queue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows([row for row in rows if row["review_flag"]])
    summary = {"source_videos": len(raw), "corrected": len(raw & corrected),
               "arm_motion": len(raw & motion), "orientation": len(raw & orientation),
               "hand_motion": len(raw & hands), "previews": len(raw & previews),
               "recordings_flagged_for_review": sum(row["review_flag"] for row in rows),
               "wrist_jumps_over_60": sum(row["left_jumps_over_60"] + row["right_jumps_over_60"]
                                          for row in rows),
               "missing_hand_motion": [f"{g}/{v}" for g, v in sorted(raw - hands)]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "missing_hand_motion"}, indent=2))
    return int(bool(raw - hands))


if __name__ == "__main__":
    raise SystemExit(main())
