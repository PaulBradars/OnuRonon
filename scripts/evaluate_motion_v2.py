#!/usr/bin/env python3
"""Combine versioned stage reports into a reproducible cross-gloss summary."""
import csv
import json
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("data/quality_reports")


def read(stage):
    path = ROOT / stage / "results.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {(row["gloss"], row["video"]): row for row in rows if not row.get("error")}


def median(values):
    numbers = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.median(numbers)) if numbers else None


def build(orientation_stage="hand_orientation_v2_corrected",
          hand_stage="hand_retarget_v2_corrected"):
    arm = read("motion_v2_corrected")
    identity = read("hand_identity_v2")
    orientation = read(orientation_stage)
    hands = read(hand_stage)
    nonmanual = read("nonmanual_v2")
    face = read("face_roi_v2")
    torso_fk = read("fk_torso_v2")
    full_face = {}
    for gloss in ("LOVE", "GUM", "TOUCH"):
        path = Path("data/face_v2") / gloss / "video01.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                full_face[(gloss, "video01")] = float(np.mean(data["face_detected"]))
    keys = sorted(set(arm) & set(identity) & set(orientation) & set(hands))
    if not keys:
        raise ValueError("No recordings have all required stage reports")
    missing = {stage: sorted(set(arm) - set(report)) for stage, report in
               (("identity", identity), ("orientation", orientation), ("hand_retarget", hands))}
    if any(missing.values()):
        raise ValueError(f"Missing required stage reports: {missing}")
    rows = []
    for key in keys:
        a, i, o, h = arm[key], identity[key], orientation[key], hands[key]
        frames = int(a["frames"])
        row = {"gloss": key[0], "video": key[1], "frames": frames,
               "identity_changed_frames": i["changed_frames"],
               "identity_ambiguous_frames": i["ambiguous_frames"],
               "arm_fk_wrist_max_cm": max(a[f"{side}_fk_wrist_error_max_cm"] for side in ("left", "right"))}
        for side in ("left", "right"):
            row[f"{side}_hand_detection_rate"] = a[f"{side}_hand_detection_rate"]
            row[f"{side}_raw_pose_wrist_p95"] = i[f"{side}_raw_pose_wrist_p95"]
            row[f"{side}_corrected_pose_wrist_p95"] = i[f"{side}_corrected_pose_wrist_p95"]
            row[f"{side}_orientation_acceptance_rate"] = o[f"{side}_accepted_frames"] / frames
            row[f"{side}_orientation_jump_p95_deg"] = h[f"{side}_wrist_rotation_jump_p95_deg"]
            row[f"{side}_rotation_jumps_over_60_deg"] = h[f"{side}_wrist_rotation_jumps_over_60_deg"]
            if f"{side}_finger_frames" in h:
                row[f"{side}_finger_shape_rate"] = h[f"{side}_finger_frames"] / frames
        row["full_frame_face_detection_rate"] = full_face.get(key)
        row["face_crop_detection_rate"] = face[key]["face_detection_rate"] if key in face else None
        row["head_jump_p95_deg"] = nonmanual[key]["head_jump_p95_deg"] if key in nonmanual else None
        row["torso_fk_wrist_max_cm"] = (max(torso_fk[key][f"{side}_wrist_error_max_cm"] for side in ("left", "right"))
                                          if key in torso_fk else None)
        row["torso_fk_head_orientation_max_deg"] = (torso_fk[key]["head_orientation_error_max_deg"]
                                                      if key in torso_fk else None)
        rows.append(row)
    groups = defaultdict(list)
    for row in rows:
        groups[row["gloss"]].append(row)
    by_gloss = []
    for gloss, subset in sorted(groups.items()):
        by_gloss.append({"gloss": gloss, "recordings": len(subset), "frames": sum(x["frames"] for x in subset),
                         "identity_changed_frames": sum(x["identity_changed_frames"] for x in subset),
                         "hand_detection_rate_median": median(x[f"{side}_hand_detection_rate"] for x in subset for side in ("left", "right")),
                         "orientation_acceptance_rate_median": median(x[f"{side}_orientation_acceptance_rate"] for x in subset for side in ("left", "right")),
                         "orientation_jump_p95_deg_median": median(x[f"{side}_orientation_jump_p95_deg"] for x in subset for side in ("left", "right")),
                         "face_crop_detection_rate_median": median(x["face_crop_detection_rate"] for x in subset)})
    summary = {"recordings": len(rows), "glosses": len(groups), "frames": sum(x["frames"] for x in rows),
               "identity_changed_frames": sum(x["identity_changed_frames"] for x in rows),
               "orientation_acceptance_rate_median": median(x[f"{side}_orientation_acceptance_rate"] for x in rows for side in ("left", "right")),
               "face_crop_recordings": sum(x["face_crop_detection_rate"] is not None for x in rows),
               "face_crop_detection_rate_median": median(x["face_crop_detection_rate"] for x in rows),
               "max_arm_fk_wrist_error_cm": max(x["arm_fk_wrist_max_cm"] for x in rows),
               "torso_fk_recordings": sum(x["torso_fk_wrist_max_cm"] is not None for x in rows),
               "max_torso_fk_wrist_error_cm": max(x["torso_fk_wrist_max_cm"] for x in rows
                                                   if x["torso_fk_wrist_max_cm"] is not None)}
    if "left_finger_shape_rate" in rows[0]:
        summary["finger_shape_rate_median"] = median(x[f"{side}_finger_shape_rate"]
                                                       for x in rows for side in ("left", "right"))
    return summary, by_gloss, rows


def review_queue(rows):
    """Heuristic triage for human review; these flags are not accuracy labels."""
    queue = []
    for row in rows:
        reasons = []
        for side in ("left", "right"):
            if row[f"{side}_orientation_acceptance_rate"] < 0.6:
                reasons.append(f"{side} orientation accepted <60%")
            if row[f"{side}_rotation_jumps_over_60_deg"] >= 3:
                reasons.append(f"{side} rotation jumps >=3")
            if row[f"{side}_hand_detection_rate"] < 0.75:
                reasons.append(f"{side} hand detected <75%")
        if row["face_crop_detection_rate"] is not None and row["face_crop_detection_rate"] < 0.9:
            reasons.append("face detected <90%")
        if reasons:
            queue.append({"gloss": row["gloss"], "video": row["video"],
                          "reasons": "; ".join(reasons),
                          "min_orientation_acceptance_rate": min(row[f"{side}_orientation_acceptance_rate"]
                                                             for side in ("left", "right")),
                          "total_rotation_jumps_over_60_deg": sum(row[f"{side}_rotation_jumps_over_60_deg"]
                                                                  for side in ("left", "right"))})
    return sorted(queue, key=lambda x: (x["min_orientation_acceptance_rate"], -x["total_rotation_jumps_over_60_deg"],
                                        x["gloss"], x["video"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orientation-stage", default="hand_orientation_v2_corrected")
    parser.add_argument("--hand-stage", default="hand_retarget_v2_corrected")
    parser.add_argument("--output-stage", default="motion_v2_cross_gloss")
    args = parser.parse_args()
    summary, by_gloss, rows = build(args.orientation_stage, args.hand_stage)
    queue = review_queue(rows)
    summary["recordings_flagged_for_review"] = len(queue)
    output = ROOT / args.output_stage
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps({"summary": summary, "by_gloss": by_gloss, "recordings": rows}, indent=2), encoding="utf-8")
    for name, table in (("by_gloss.csv", by_gloss), ("recordings.csv", rows),
                        ("review_queue.csv", queue)):
        with (output / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]) if table else
                                    ["gloss", "video", "reasons", "min_orientation_acceptance_rate",
                                     "total_rotation_jumps_over_60_deg"])
            writer.writeheader()
            writer.writerows(table)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
