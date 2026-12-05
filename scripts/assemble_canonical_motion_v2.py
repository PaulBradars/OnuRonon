#!/usr/bin/env python3
"""Assemble avatar-independent torso, hand, and face channels for training/review."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
FINGER_START = (1, 5, 9, 13, 17)


def angle_degrees(a, b):
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if not np.isfinite(length) or length < 1e-8:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / length, -1, 1))))


def finger_bend(hand):
    output = np.full((len(hand), 5, 2), np.nan, np.float32)
    for t in range(len(hand)):
        for finger, start in enumerate(FINGER_START):
            points = hand[t, start:start + 4]
            if not np.isfinite(points).all():
                continue
            for joint in (1, 2):
                output[t, finger, joint - 1] = angle_degrees(points[joint] - points[joint - 1],
                                                             points[joint + 1] - points[joint])
    return output


def avatar_to_torso(rotation, mapping):
    """Undo only the avatar mapping; the input already contains the torso transform."""
    return np.einsum("ij,tjk->tik", mapping.T, rotation)


def validate(arrays):
    times = arrays["timestamps_ms"]
    count = len(times)
    if times.ndim != 1 or not count or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid canonical timestamps")
    shapes = {"pose_body": (count, 33, 3), "torso_basis_pose_world": (count, 3, 3),
              "face_image_xy": (count, 478, 2), "face_valid": (count,)}
    for side in SIDES:
        shapes.update({f"{side}_wrist_body": (count, 3),
                       f"{side}_hand_local_m": (count, 21, 3),
                       f"{side}_hand_local_normalized": (count, 21, 3),
                       f"{side}_hand_to_torso_rotation": (count, 3, 3),
                       f"{side}_finger_bend_deg": (count, 5, 2),
                       f"{side}_orientation_valid": (count,)})
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError(f"Invalid {key} shape: {arrays[key].shape}")
    for side in SIDES:
        rotations = arrays[f"{side}_hand_to_torso_rotation"]
        valid = arrays[f"{side}_orientation_valid"]
        if valid.any() and not np.allclose(rotations[valid].transpose(0, 2, 1) @ rotations[valid], np.eye(3), atol=1e-3):
            raise ValueError(f"Invalid {side} hand orientation")


def process(motion_path, orientation_path, face_path, output_path):
    with np.load(motion_path, allow_pickle=False) as motion, np.load(orientation_path, allow_pickle=False) as orientation:
        times = motion["timestamps_ms"]
        if not np.array_equal(times, orientation["timestamps_ms"]):
            raise ValueError("Motion and orientation timestamps differ")
        count = len(times)
        basis = motion["torso_basis_pose_world"].astype(float)
        mapping = motion["source_to_avatar_rotation"].astype(float)
        torso_aligned = str(orientation["pipeline_version"]) == "2.1_torso_frame_projection_candidate"
        output = {"timestamps_ms": times, "gloss": motion["gloss"],
                  "video_id": np.array(motion_path.stem.removesuffix("_motion_v2")),
                  "signer_id": np.array("unknown"), "source_video": motion["source_video"],
                  "pipeline_version": np.array("2.1_canonical_torso_frame_candidate" if torso_aligned
                                               else "2.0_canonical_avatar_independent"),
                  "pose_body": motion["pose_body"],
                  "torso_basis_pose_world": motion["torso_basis_pose_world"],
                  "shoulder_center_pose_world": motion["shoulder_center_pose_world"],
                  "body_scale_m": motion["body_scale_m"],
                  "timestamp_discontinuity": motion["timestamp_discontinuity"],
                  "hand_identity_changed": motion["hand_identity_changed"],
                  "hand_identity_ambiguous": motion["hand_identity_ambiguous"]}
        for side in SIDES:
            prefix = f"{side}_"
            local = motion[prefix + "hand_local"].astype(float)
            observed = motion[prefix + "hand_observed"].astype(bool)
            scales = (np.linalg.norm(local[:, 9], axis=1)
                      + np.linalg.norm(local[:, 5] - local[:, 17], axis=1)) / 2
            available = scales[observed & np.isfinite(scales) & (scales > 1e-8)]
            hand_scale = float(np.median(available)) if len(available) else np.nan
            normalized = local / hand_scale if np.isfinite(hand_scale) else np.full_like(local, np.nan)
            avatar_rotation = orientation[prefix + "world_to_avatar_rotation"].astype(float)
            palm_avatar = orientation[prefix + "palm_basis_avatar"].astype(float)
            if torso_aligned:
                hand_to_torso = avatar_to_torso(avatar_rotation, mapping)
                palm_torso = avatar_to_torso(palm_avatar, mapping)
            else:
                hand_to_torso = np.einsum("tij,jk,tkl->til", basis.transpose(0, 2, 1), mapping.T, avatar_rotation)
                palm_torso = np.einsum("tij,jk,tkl->til", basis.transpose(0, 2, 1), mapping.T, palm_avatar)
            valid = orientation[prefix + "orientation_accepted"] & observed & motion[prefix + "wrist_usable"]
            valid &= np.isfinite(hand_to_torso).all(axis=(1, 2))
            hand_to_torso[~valid] = np.nan
            palm_torso[~valid] = np.nan
            output[prefix + "wrist_body"] = motion[prefix + "wrist_body"]
            output[prefix + "wrist_observed"] = motion[prefix + "wrist_observed"]
            output[prefix + "wrist_estimated"] = motion[prefix + "wrist_estimated"]
            output[prefix + "wrist_usable"] = motion[prefix + "wrist_usable"]
            output[prefix + "hand_local_m"] = local.astype(np.float32)
            output[prefix + "hand_local_normalized"] = normalized.astype(np.float32)
            output[prefix + "hand_scale_m"] = np.float32(hand_scale)
            output[prefix + "hand_observed"] = observed
            output[prefix + "hand_to_torso_rotation"] = hand_to_torso.astype(np.float32)
            output[prefix + "palm_normal_torso"] = palm_torso[:, :, 2].astype(np.float32)
            output[prefix + "palm_forward_torso"] = palm_torso[:, :, 1].astype(np.float32)
            output[prefix + "finger_bend_deg"] = finger_bend(local)
            output[prefix + "orientation_valid"] = valid
            output[prefix + "projection_error_over_span"] = orientation[prefix + "projection_error_over_span"]
            output[prefix + "hand_wrist_image_xy"] = motion[prefix + "hand_wrist_image_xy"]
            output[prefix + "pose_wrist_image_xy"] = motion[prefix + "pose_wrist_image_xy"]
        if face_path.is_file():
            with np.load(face_path, allow_pickle=False) as face:
                if not np.array_equal(times, face["timestamps_ms"]):
                    raise ValueError("Motion and face timestamps differ")
                output["face_image_xy"] = face["face_image_xy"]
                output["face_valid"] = face["face_detected"]
                output["face_transform_crop_camera"] = face["face_transform_crop_camera"]
                output["face_blendshape_names"] = face["face_blendshape_names"]
                output["face_blendshape_scores"] = face["face_blendshape_scores"]
        else:
            output["face_image_xy"] = np.full((count, 478, 2), np.nan, np.float32)
            output["face_valid"] = np.zeros(count, bool)
            output["face_transform_crop_camera"] = np.full((count, 4, 4), np.nan, np.float32)
            output["face_blendshape_names"] = np.empty(0, dtype="U64")
            output["face_blendshape_scores"] = np.empty((count, 0), np.float32)
    validate(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as stored:
            if set(stored.files) != set(output) or any(
                not np.array_equal(stored[key], value, equal_nan=True) if value.dtype.kind in "fc"
                else not np.array_equal(stored[key], value)
                for key, value in output.items()
            ):
                raise ValueError(f"Existing canonical output differs: {output_path}")
        status = "existing_verified"
    else:
        np.savez_compressed(output_path, **output)
        status = "created"
    return {"gloss": str(output["gloss"]), "video": str(output["video_id"]),
            "frames": count, "face_frames": int(output["face_valid"].sum()),
            "left_hand_orientation_frames": int(output["left_orientation_valid"].sum()),
            "right_hand_orientation_frames": int(output["right_orientation_valid"].sum()), "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, default=Path("data/processed/motion_v2_corrected"))
    parser.add_argument("--orientation-root", type=Path, default=Path("data/processed/hand_orientation_v2_corrected"))
    parser.add_argument("--face-root", type=Path, default=Path("data/processed/face_roi_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/canonical_motion_v2"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/canonical_motion_v2"))
    args = parser.parse_args()
    rows = []
    for motion in sorted(args.motion_root.glob("*/*_motion_v2.npz")):
        gloss = motion.parent.name
        video = motion.stem.removesuffix("_motion_v2")
        orientation = args.orientation_root / gloss / f"{video}_hand_orientation_v2.npz"
        face = args.face_root / gloss / f"{video}_face_roi_v2.npz"
        output = args.output_root / gloss / f"{video}_canonical_v2.npz"
        try:
            row = process(motion, orientation, face, output)
            row["error"] = ""
            print(row["status"].upper(), motion)
        except (OSError, ValueError, KeyError) as exc:
            row = {"gloss": gloss, "video": video, "error": str(exc)}
            print("ERROR", motion, exc)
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
