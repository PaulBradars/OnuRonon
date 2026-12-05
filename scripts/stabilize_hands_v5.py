#!/usr/bin/env python3
"""Create a separate, temporally stabilized candidate from image-aligned v4 hands."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from src.rotation_math import quat_angle_degrees, sign_continuity


def repair_jumps(values, valid, threshold=60.0):
    result = values.copy()
    repaired = np.zeros(len(values), bool)
    jumps = [i for i in range(1, len(values)) if valid[i - 1] and valid[i]
             and np.isfinite(values[i - 1:i + 1]).all()
             and quat_angle_degrees(values[i - 1], values[i]) > threshold]
    groups = []
    for index in jumps:
        if groups and index - groups[-1][-1] <= 3:
            groups[-1].append(index)
        else:
            groups.append([index])
    for group in groups:
        run_start = group[0] - 1
        run_end = group[-1]
        while run_start > 0 and valid[run_start - 1] and np.isfinite(values[run_start - 1]).all():
            run_start -= 1
        while run_end + 1 < len(values) and valid[run_end + 1] and np.isfinite(values[run_end + 1]).all():
            run_end += 1
        start = max(run_start, group[0] - 2)
        end = min(run_end, group[-1] + 2)
        if end - start > 16 or start == end:
            continue
        if not np.all(valid[start:end + 1]) or not np.isfinite(values[start:end + 1]).all():
            continue
        if group[-1] == run_end and start < group[0]:
            # No observation after the jump before tracking drops out.
            result[group[0]:end + 1] = values[group[0] - 1]
            repaired[group[0]:end + 1] = True
            continue
        interpolation = Slerp([start, end], Rotation.from_quat(values[[start, end]]))
        result[start + 1:end] = interpolation(np.arange(start + 1, end)).as_quat()
        repaired[start + 1:end] = True
    return result, repaired


def smooth_holds(values, hold, radius):
    result = values.copy()
    smoothed = np.zeros(len(values), bool)
    for i in range(len(values)):
        if not hold[i] or not np.isfinite(values[i]).all():
            continue
        indices = [j for j in range(max(0, i - radius), min(len(values), i + radius + 1))
                   if hold[j] and np.isfinite(values[j]).all()
                   and not np.any(~hold[min(i, j):max(i, j) + 1])]
        if len(indices) < 3:
            continue
        center = Rotation.from_quat(values[i])
        relative = (center.inv() * Rotation.from_quat(values[indices])).as_rotvec()
        weights = np.array([radius + 1 - abs(j - i) for j in indices], float)
        result[i] = (center * Rotation.from_rotvec(np.average(relative, axis=0, weights=weights))).as_quat()
        smoothed[i] = True
    return result, smoothed


def hold_masks(raw, side):
    points = raw[f"{side}_hand_normalized"][:, :, :2].astype(float)
    points *= np.array([float(raw["width"]), float(raw["height"])])
    valid = raw[f"{side}_hand_valid"].astype(bool)
    key = points[:, [0, 5, 9, 17]]
    wrist_speed = np.linalg.norm(np.diff(key[:, 0], axis=0), axis=1)
    shape_speed = np.median(np.linalg.norm(np.diff(key[:, 1:] - key[:, :1], axis=0), axis=2), axis=1)
    wrist = np.zeros(len(points), bool)
    finger = np.zeros(len(points), bool)
    for i in range(2, len(points) - 2):
        if not np.all(valid[i - 2:i + 3]):
            continue
        wrist[i] = np.median(wrist_speed[i - 2:i + 2]) <= 3.5
        finger[i] = np.median(shape_speed[i - 2:i + 2]) <= 3.5
    return wrist, finger


def process(hand_path, landmark_path, output_path):
    with np.load(hand_path, allow_pickle=False) as source, np.load(landmark_path, allow_pickle=False) as raw:
        if not np.array_equal(source["timestamps_ms"], raw["timestamps_ms"]):
            raise ValueError(f"Timestamp mismatch: {hand_path}")
        result = {key: source[key].copy() for key in source.files}
        result["pipeline_version"] = np.array("2.3_temporal_stabilization_candidate")
        row = {"gloss": hand_path.parent.name, "video": hand_path.stem.removesuffix("_hand_retarget_v2")}
        for side in ("left", "right"):
            wrist_hold, finger_hold = hold_masks(raw, side)
            valid = source[f"{side}_valid"].astype(bool)
            wrist_key = f"{side}Hand"
            original = source[wrist_key]
            repaired, repair_mask = repair_jumps(original, valid)
            result[wrist_key], smooth_mask = smooth_holds(repaired, wrist_hold & valid & ~repair_mask, 3)
            result[wrist_key] = sign_continuity(result[wrist_key]).astype(np.float32)
            finger_count = 0
            for key in source.files:
                if not key.startswith(side) or key == wrist_key or source[key].ndim != 2 or source[key].shape[1] != 4:
                    continue
                track = source[key]
                result[key], mask = smooth_holds(track, finger_hold & ~repair_mask, 2)
                result[key] = sign_continuity(result[key]).astype(np.float32)
                finger_count += int(mask.sum())
            result[f"{side}_palm_jump_repaired"] = repair_mask
            result[f"{side}_wrist_hold_smoothed"] = smooth_mask
            row[f"{side}_jump_frames_repaired"] = int(repair_mask.sum())
            row[f"{side}_wrist_hold_frames_smoothed"] = int(smooth_mask.sum())
            row[f"{side}_finger_joint_frames_smoothed"] = finger_count
            def count_jumps(track):
                return sum(valid[i - 1] and valid[i] and
                           quat_angle_degrees(track[i - 1], track[i]) > 60
                           for i in range(1, len(track)) if np.isfinite(track[i - 1:i + 1]).all())
            row[f"{side}_jumps_before"] = count_jumps(original)
            row[f"{side}_jumps_after"] = count_jumps(result[wrist_key])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **result)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-root", type=Path, default=Path("data/processed/hand_retarget_v4_full"))
    parser.add_argument("--landmark-root", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/hand_retarget_v5_stabilized"))
    parser.add_argument("--report", type=Path, default=Path("data/quality_reports/v5_stabilized/recordings.csv"))
    args = parser.parse_args()
    landmark_roots = args.landmark_root or [Path("data/landmarks_v2_corrected"), Path("data/landmarks_v4_full_corrected")]
    rows = []
    for hand in sorted(args.hand_root.glob("*/*_hand_retarget_v2.npz")):
        gloss = hand.parent.name
        video = hand.stem.removesuffix("_hand_retarget_v2")
        raw = next((candidate for root in landmark_roots
                    if (candidate := root / gloss / f"{video}_landmarks.npz").is_file()), None)
        if raw is None:
            raise FileNotFoundError(f"Landmarks for {gloss}/{video}")
        rows.append(process(hand, raw, args.output_root / gloss / hand.name))
        if len(rows) % 100 == 0:
            print(f"Stabilized {len(rows)} recordings", flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Finished {len(rows)} recordings; report: {args.report}")


if __name__ == "__main__":
    main()
