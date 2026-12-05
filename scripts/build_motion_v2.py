#!/usr/bin/env python3
"""Preserve signer wrist targets and solve avatar arm geometry independently.

Legacy landmark NPZ files are read only. No inferred monocular depth is added
to hand-world landmarks, which remain wrist-local geometry.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_vrm_arm_rotations import generate_arm_rotations, inspect_avatar

ARMS = {"left": (11, 13, 15), "right": (12, 14, 16)}
EPS = 1e-8


def unit(value):
    length = float(np.linalg.norm(value))
    return value / length if np.isfinite(length) and length > EPS else None


def body_frames(pose):
    """Columns are torso right, up, front in MediaPipe pose-world axes."""
    count = len(pose)
    origin = np.full((count, 3), np.nan)
    basis = np.full((count, 3, 3), np.nan)
    widths = []
    for t, frame in enumerate(pose):
        ls, rs, lh, rh = frame[[11, 12, 23, 24], :3]
        if not np.isfinite([ls, rs, lh, rh]).all():
            continue
        right = unit(rs - ls)
        up = unit((ls + rs - lh - rh) / 2)
        front = unit(np.cross(right, up)) if right is not None and up is not None else None
        up = unit(np.cross(front, right)) if front is not None else None
        if right is None or up is None or front is None:
            continue
        origin[t] = (ls + rs) / 2
        basis[t] = np.column_stack((right, up, front))
        widths.append(np.linalg.norm(rs - ls))
    if not widths:
        raise ValueError("No valid torso frame")
    return origin, basis, float(np.median(widths))


def short_gap(points, valid, max_gap, times=None):
    """Time-aware interpolation, only inside a bracketed short gap."""
    result = points.copy()
    estimated = np.zeros(len(valid), bool)
    if times is None:
        times = np.arange(len(points), dtype=float)
    good = np.flatnonzero(valid & np.isfinite(points).all(axis=1))
    for a, b in zip(good[:-1], good[1:]):
        if b - a - 1 > max_gap:
            continue
        for t in range(a + 1, b):
            fraction = (times[t] - times[a]) / (times[b] - times[a])
            result[t] = (1 - fraction) * points[a] + fraction * points[b]
            estimated[t] = True
    return result, estimated


def solve_arm(shoulder, wrist, measured_elbow, upper_length, forearm_length, previous_pole=None):
    """Two-bone IK with measured elbow as pole; preserve reachable wrists."""
    ray = wrist - shoulder
    distance = float(np.linalg.norm(ray))
    if not np.isfinite(distance) or distance < EPS:
        return None
    axis = ray / distance
    low = abs(upper_length - forearm_length) + 1e-6
    high = upper_length + forearm_length - 1e-6
    reach = float(np.clip(distance, low, high))
    target = shoulder + axis * reach
    along = (upper_length**2 - forearm_length**2 + reach**2) / (2 * reach)
    radius = float(np.sqrt(max(0.0, upper_length**2 - along**2)))
    center = shoulder + axis * along
    pole = measured_elbow - center
    pole -= axis * np.dot(pole, axis)
    pole = unit(pole)
    if pole is None and previous_pole is not None:
        pole = previous_pole - axis * np.dot(previous_pole, axis)
        pole = unit(pole)
    if pole is None:
        reference = np.eye(3)[np.argmin(np.abs(axis))]
        pole = unit(reference - axis * np.dot(reference, axis))
    elbow = center + radius * pole
    return np.stack((shoulder, elbow, target)), pole, distance - reach


def hand_local(world):
    """Retain measured wrist-local finger geometry; world origin is not a pose origin."""
    result = world[:, :, :3].copy()
    wrist = result[:, :1].copy()
    result -= wrist
    return result.astype(np.float32)


def verify_existing(path, expected):
    """Accept a repeat run only if every stored array matches this computation."""
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(expected):
            raise ValueError(f"Existing output has a different schema: {path}")
        for key, wanted in expected.items():
            actual = saved[key]
            if actual.shape != wanted.shape or actual.dtype != wanted.dtype:
                raise ValueError(f"Existing output differs at {key}: {path}")
            equal = np.array_equal(actual, wanted, equal_nan=True) if actual.dtype.kind in "fc" else np.array_equal(actual, wanted)
            if not equal:
                raise ValueError(f"Existing output differs at {key}: {path}")


def process_file(path, output_root, rig, mapping, max_gap):
    with np.load(path, allow_pickle=False) as loaded:
        data = {key: loaded[key] for key in loaded.files}
    pose = data["pose_world"][:, :, :3].astype(float)
    times = data["timestamps_ms"].astype(float)
    if len(times) != len(pose) or np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotonic or mismatched timestamps")
    origin, basis, width = body_frames(pose)
    body = np.einsum("tji,tik->tjk", pose - origin[:, None, :], basis) / width
    body[~np.isfinite(pose).all(axis=2)] = np.nan
    out = {"timestamps_ms": times.astype(np.int64), "pose_body": body.astype(np.float32),
           "torso_basis_pose_world": basis.astype(np.float32), "shoulder_center_pose_world": origin.astype(np.float32),
           "body_scale_m": np.float32(width), "source_video": data["source_video"],
           "gloss": data["gloss"], "pipeline_version": np.array("2.0"),
           "source_to_avatar_rotation": mapping.astype(np.float32)}
    for key in ("hand_identity_changed", "hand_identity_ambiguous",
                "hand_identity_assignment_margin", "hand_identity_source_label"):
        if key in data:
            out[key] = data[key]
    intervals = np.diff(times)
    median_interval = float(np.median(intervals)) if len(intervals) else 0.0
    discontinuity = np.zeros(len(times), bool)
    if median_interval > 0:
        discontinuity[1:] = intervals > 1.5 * median_interval
    out["timestamp_discontinuity"] = discontinuity
    avatar_width = float(np.linalg.norm(rig["right"]["rest_upper_position"] - rig["left"]["rest_upper_position"]))
    row = {"gloss": path.parent.name, "video": path.stem.removesuffix("_landmarks"), "frames": len(times),
           "body_scale_m": width, "avatar_shoulder_width_m": avatar_width,
           "timestamp_discontinuities": int(discontinuity.sum()),
           "pose_detection_rate": float(np.mean(data["pose_valid"]))}
    pose_image = data["pose_normalized"][:, :, :2]
    hand_image = {side: data[f"{side}_hand_normalized"][:, 0, :2] for side in ARMS}
    both_hands = (data["pose_valid"] & data["left_hand_valid"] & data["right_hand_valid"]
                  & np.isfinite(pose_image[:, [15, 16]]).all(axis=(1, 2))
                  & np.isfinite(hand_image["left"]).all(axis=1)
                  & np.isfinite(hand_image["right"]).all(axis=1))
    normal_cost = (np.linalg.norm(hand_image["left"] - pose_image[:, 15], axis=1)
                   + np.linalg.norm(hand_image["right"] - pose_image[:, 16], axis=1))
    swapped_cost = (np.linalg.norm(hand_image["left"] - pose_image[:, 16], axis=1)
                    + np.linalg.norm(hand_image["right"] - pose_image[:, 15], axis=1))
    swap_warning = both_hands & (swapped_cost + 0.03 < normal_cost)
    out["hand_identity_swap_warning"] = swap_warning
    row["hand_identity_swap_warnings"] = int(swap_warning.sum())
    for side, (s, e, w) in ARMS.items():
        prefix = f"{side}_"
        out[prefix + "hand_local"] = hand_local(data[prefix + "hand_world"])
        out[prefix + "hand_observed"] = data[prefix + "hand_valid"].astype(bool)
        out[prefix + "hand_wrist_image_xy"] = hand_image[side].astype(np.float32)
        out[prefix + "pose_wrist_image_xy"] = pose_image[:, w].astype(np.float32)
        agreement = np.linalg.norm(hand_image[side] - pose_image[:, w], axis=1)
        agreement[~(data[prefix + "hand_valid"] & data["pose_valid"])] = np.nan
        out[prefix + "wrist_image_disagreement"] = agreement.astype(np.float32)
        row[prefix + "hand_detection_rate"] = float(np.mean(data[prefix + "hand_valid"]))
        finite_agreement = agreement[np.isfinite(agreement)]
        row[prefix + "wrist_image_disagreement_median"] = float(np.median(finite_agreement)) if len(finite_agreement) else None
        row[prefix + "wrist_image_disagreement_p95"] = float(np.percentile(finite_agreement, 95)) if len(finite_agreement) else None
        out[prefix + "palm_orientation_uncalibrated"] = np.array(True)
        observed = data["pose_valid"].astype(bool) & np.isfinite(body[:, [s, e, w]]).all(axis=(1, 2))
        wrist_body, estimated = short_gap(body[:, w].copy(), observed, max_gap, times)
        elbow_body, _ = short_gap(body[:, e].copy(), observed, max_gap, times)
        shoulder_body, _ = short_gap(body[:, s].copy(), observed, max_gap, times)
        usable = observed | estimated
        targets = np.full((len(times), 3, 3), np.nan, np.float32)
        target_wrist = np.full((len(times), 3), np.nan, np.float32)
        unreachable = np.zeros(len(times), bool)
        previous_pole = None
        old_error = []
        new_error = []
        for t in np.flatnonzero(usable):
            anchor = rig[side]["rest_upper_position"]
            shoulder = anchor
            wrist = anchor + ((wrist_body[t] - shoulder_body[t]) * avatar_width) @ mapping.T
            elbow = anchor + ((elbow_body[t] - shoulder_body[t]) * avatar_width) @ mapping.T
            solved = solve_arm(shoulder, wrist, elbow, rig[side]["upper_length"],
                               rig[side]["forearm_length"], previous_pole)
            if solved is None:
                usable[t] = False
                continue
            targets[t], previous_pole, clipping = solved
            target_wrist[t] = wrist
            unreachable[t] = abs(clipping) > 1e-5
            if observed[t]:
                new_error.append(float(np.linalg.norm(targets[t, 2] - wrist)))
                old_elbow = anchor + unit((body[t, e] - body[t, s]) @ mapping.T) * 0.2404
                old_wrist = old_elbow + unit((body[t, w] - body[t, e]) @ mapping.T) * 0.2642
                old_error.append(float(np.linalg.norm(old_wrist - wrist)))
        out[prefix + "wrist_body"] = wrist_body.astype(np.float32)
        out[prefix + "wrist_observed"] = observed
        out[prefix + "wrist_estimated"] = estimated
        out[prefix + "wrist_usable"] = usable
        out[prefix + "avatar_wrist_target"] = target_wrist
        out[prefix + "avatar_arm_targets"] = targets
        out[prefix + "avatar_unreachable"] = unreachable
        rotations = generate_arm_rotations(targets, usable, rig[side])
        out[prefix + "upper_arm_local_quat"] = rotations["upper"]
        out[prefix + "lower_arm_local_quat"] = rotations["lower"]
        row[prefix + "observed_frames"] = int(observed.sum())
        row[prefix + "estimated_frames"] = int(estimated.sum())
        row[prefix + "unreachable_frames"] = int(unreachable.sum())
        row[prefix + "legacy_wrist_error_median_cm"] = float(np.median(old_error) * 100) if old_error else None
        row[prefix + "v2_wrist_error_median_cm"] = float(np.median(new_error) * 100) if new_error else None
        row[prefix + "v2_wrist_error_max_cm"] = float(np.max(new_error) * 100) if new_error else None
        row[prefix + "fk_wrist_error_max_cm"] = float(np.max(rotations["wrist_error"]) * 100) if len(rotations["wrist_error"]) else None
    output = output_root / path.parent.name / f"{row['video']}_motion_v2.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        verify_existing(output, out)
        row["status"] = "existing_verified"
    else:
        np.savez_compressed(output, **out)
        row["status"] = "created"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/motion_v2.json"))
    parser.add_argument("--gloss")
    args = parser.parse_args()
    # Windows PowerShell 5.1 writes a UTF-8 BOM with Set-Content -Encoding utf8.
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    mapping = np.asarray(config["source_to_avatar_rotation"], float)
    if mapping.shape != (3, 3) or not np.allclose(mapping.T @ mapping, np.eye(3)) or np.linalg.det(mapping) < 0.999:
        raise ValueError("source_to_avatar_rotation must be a proper orthonormal rotation")
    rig = inspect_avatar(config["avatar"])
    pattern = f"{args.gloss}/*_landmarks.npz" if args.gloss else "*/*_landmarks.npz"
    files = sorted(Path(config["input_root"]).glob(pattern))
    if not files:
        parser.error("No landmark files found")
    rows = []
    for path in files:
        try:
            row = process_file(path, Path(config["output_root"]), rig, mapping, config["max_gap_frames"])
            row["error"] = ""
            print(row["status"].upper(), path)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            row = {"gloss": path.parent.name, "video": path.stem, "error": str(exc)}
            print("ERROR", path, exc)
        rows.append(row)
    report_root = Path(config["report_root"])
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
