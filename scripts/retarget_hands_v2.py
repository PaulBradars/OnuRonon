#!/usr/bin/env python3
"""Candidate VRM wrist and finger rotations from calibrated hand observations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.projection_alignment import fit_orthographic, palm_basis
from src.rotation_math import (matrix_to_quat, pure_rotation, quat_angle_degrees,
                               quat_to_matrix, rotation_between, sign_continuity, unit)
from scripts.inspect_vrm_rest_pose import get_world_transform, load_gltf

FINGERS = {
    "Thumb": ("ThumbMetacarpal", "ThumbProximal", "ThumbDistal", 1),
    "Index": ("IndexProximal", "IndexIntermediate", "IndexDistal", 5),
    "Middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal", 9),
    "Ring": ("RingProximal", "RingIntermediate", "RingDistal", 13),
    "Little": ("LittleProximal", "LittleIntermediate", "LittleDistal", 17),
}


def inspect_rig(path: Path):
    gltf = load_gltf(path)
    nodes = gltf["nodes"]
    mapping = {name: value["node"] for name, value in
               gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items() if "node" in value}
    parents = {child: parent for parent, node in enumerate(nodes) for child in node.get("children", [])}
    cache = {}
    def world(name):
        return get_world_transform(mapping[name], nodes, parents, cache)
    result = {}
    for side in ("left", "right"):
        hand_id = mapping[f"{side}Hand"]
        lower_id = mapping[f"{side}LowerArm"]
        upper_id = mapping[f"{side}UpperArm"]
        hand = world(f"{side}Hand")
        palm_points = np.zeros((21, 3))
        palm_points[0] = hand[:3, 3]
        for name, index in (("IndexProximal", 5), ("MiddleProximal", 9), ("LittleProximal", 17)):
            palm_points[index] = world(f"{side}{name}")[:3, 3]
        palm_rest_vectors = palm_points[[5, 9, 17]] - palm_points[0]
        bones = {}
        for names in FINGERS.values():
            sequence = names[:3]
            for i, suffix in enumerate(sequence):
                name = f"{side}{suffix}"
                transform = world(name)
                if i < 2:
                    vector = world(f"{side}{sequence[i+1]}")[:3, 3] - transform[:3, 3]
                else:
                    previous = world(f"{side}{sequence[i-1]}")[:3, 3]
                    vector = transform[:3, 3] - previous
                bones[name] = {"rotation": pure_rotation(transform), "direction": unit(vector)}
        result[side] = {"hand_rest_rotation": pure_rotation(hand),
                        "palm_rest_basis": palm_basis(palm_points),
                        "palm_rest_vectors": palm_rest_vectors,
                        "upper_parent_rest_rotation": pure_rotation(get_world_transform(parents[upper_id], nodes, parents, cache)),
                        "hand_parent_node": lower_id, "hand_node": hand_id, "bones": bones}
    return result


def retarget_frame(hand_world, hand_to_avatar, desired_palm, upper_quat, lower_quat, rig, side):
    if not (np.isfinite(hand_world).all() and np.isfinite(hand_to_avatar).all()
            and np.isfinite(desired_palm).all() and np.isfinite(upper_quat).all()
            and np.isfinite(lower_quat).all()):
        return None
    wrist_delta = desired_palm @ rig["palm_rest_basis"].T
    wrist_world = wrist_delta @ rig["hand_rest_rotation"]
    lower_world = (rig["upper_parent_rest_rotation"] @ quat_to_matrix(upper_quat)
                   @ quat_to_matrix(lower_quat))
    result = {f"{side}Hand": matrix_to_quat(lower_world.T @ wrist_world)}
    direction_errors = []
    for finger, (*sequence, start) in FINGERS.items():
        parent_world = wrist_world
        for segment, suffix in enumerate(sequence):
            name = f"{side}{suffix}"
            source_direction = hand_world[start + segment + 1] - hand_world[start + segment]
            desired = unit(hand_to_avatar @ source_direction)
            if desired is None:
                return None
            rest = rig["bones"][name]
            base_direction = wrist_delta @ rest["direction"]
            base_world = wrist_delta @ rest["rotation"]
            world_target = rotation_between(base_direction, desired) @ base_world
            result[name] = matrix_to_quat(parent_world.T @ world_target)
            achieved = unit(world_target @ rest["rotation"].T @ rest["direction"])
            direction_errors.append(float(np.degrees(np.arccos(np.clip(np.dot(achieved, desired), -1, 1)))))
            parent_world = world_target
    return result, max(direction_errors)


def retarget_local_fingers(hand_world, upper_quat, lower_quat, rig, side):
    """Preserve finger shape in the palm frame when global palm orientation is uncertain."""
    source_palm = palm_basis(hand_world)
    if source_palm is None:
        return None
    hand_to_rest = rig["palm_rest_basis"] @ source_palm.T
    calculated = retarget_frame(hand_world, hand_to_rest, rig["palm_rest_basis"],
                                upper_quat, lower_quat, rig, side)
    if calculated is None:
        return None
    tracks, error = calculated
    tracks.pop(f"{side}Hand")
    return tracks, error


def image_aligned_hand(hand_world, hand_image, pose_image, avatar_shoulder_width,
                       camera_to_avatar):
    """Place observed hand pixels in the avatar camera plane; retain estimated depth.

    The source hand-world landmarks can disagree with the image even when both
    are finite. Image x/y therefore take precedence. Depth remains a monocular
    estimate and is centered at the observed wrist.
    """
    if not (np.isfinite(hand_world).all() and np.isfinite(hand_image).all()
            and np.isfinite(pose_image).all() and np.isfinite(camera_to_avatar).all()):
        return None
    shoulder_span = float(np.linalg.norm(pose_image[11] - pose_image[12]))
    if shoulder_span < 1e-6 or not np.isfinite(avatar_shoulder_width):
        return None
    fit = fit_orthographic(hand_world, hand_image)
    if fit is None:
        return None
    metres_per_pixel = avatar_shoulder_width / shoulder_span
    xy = (hand_image - hand_image[0]) * metres_per_pixel
    depth = ((hand_world - hand_world[0]) @ fit.source_to_camera[:, 2]
             * fit.pixels_per_unit * metres_per_pixel)
    camera_points = np.column_stack((xy, depth))
    avatar_points = camera_points @ camera_to_avatar.T
    return avatar_points if palm_basis(avatar_points) is not None else None


def fit_image_palm(hand_image, pose_image, avatar_shoulder_width, camera_to_avatar,
                   rig, previous_delta=None):
    """Fit the avatar's actual palm roots to the observed image palm roots."""
    shoulder_span = float(np.linalg.norm(pose_image[11] - pose_image[12]))
    if shoulder_span < 1e-6:
        return None
    target = (hand_image[[5, 9, 17]] - hand_image[0]) * avatar_shoulder_width / shoulder_span
    rest = rig["palm_rest_vectors"]
    if not np.isfinite(target).all():
        return None
    def residual(parameters):
        rotated = rest @ Rotation.from_rotvec(parameters[:3]).as_matrix().T
        projected = (rotated @ camera_to_avatar[:, :2]) * parameters[3]
        return np.r_[(projected - target).ravel(), (parameters[3] - 1.0) * 0.01]
    starts = [np.array([0., 0., 0., 1.])]
    if previous_delta is not None:
        starts.insert(0, np.r_[Rotation.from_matrix(previous_delta).as_rotvec(), 1.])
    candidates = [least_squares(residual, start, bounds=([-10.] * 3 + [0.5],
                                                            [10.] * 3 + [2.]), max_nfev=50)
                  for start in starts]
    if previous_delta is None:
        selected = min(candidates, key=lambda item: np.linalg.norm(item.fun))
    else:
        selected = min(candidates, key=lambda item: np.linalg.norm(item.fun)
                       + 0.002 * np.linalg.norm(
                           Rotation.from_matrix(previous_delta.T @
                                                Rotation.from_rotvec(item.x[:3]).as_matrix()).as_rotvec()))
    delta = Rotation.from_rotvec(selected.x[:3]).as_matrix()
    return delta @ rig["palm_rest_basis"], delta, float(np.linalg.norm(selected.fun[:6]))


def process(landmark_path, motion_path, orientation_path, rig, output_path,
            local_finger_fallback=False, image_aligned=False):
    with np.load(landmark_path, allow_pickle=False) as raw, np.load(motion_path, allow_pickle=False) as motion, np.load(orientation_path, allow_pickle=False) as orientation:
        times = motion["timestamps_ms"]
        if not (np.array_equal(times, raw["timestamps_ms"]) and np.array_equal(times, orientation["timestamps_ms"])):
            raise ValueError("Timestamp mismatch")
        tracks = {f"{side}{suffix}": np.full((len(times), 4), np.nan, np.float32)
                  for side in ("left", "right") for suffix in
                  ("Hand", *(name for items in FINGERS.values() for name in items[:3]))}
        valid = {side: np.zeros(len(times), bool) for side in ("left", "right")}
        finger_valid = {side: np.zeros(len(times), bool) for side in ("left", "right")}
        max_direction_error = []
        for side in ("left", "right"):
            previous_delta = None
            for t in range(len(times)):
                wrist_accepted = bool(orientation[f"{side}_orientation_accepted"][t])
                if image_aligned and raw[f"{side}_hand_valid"][t]:
                    shoulder_targets = [motion[f"{s}_avatar_arm_targets"][t, 0]
                                        for s in ("left", "right")]
                    avatar_width = float(np.linalg.norm(shoulder_targets[0] - shoulder_targets[1]))
                    torso_basis = motion["torso_basis_pose_world"][t]
                    camera_to_avatar = (motion["source_to_avatar_rotation"] @ torso_basis.T
                                        @ orientation["pose_to_camera_rotation"])
                    image_scale = np.array([float(raw["width"]), float(raw["height"])])
                    points = image_aligned_hand(raw[f"{side}_hand_world"][t, :, :3],
                                                raw[f"{side}_hand_normalized"][t, :, :2] * image_scale,
                                                raw["pose_normalized"][t, :, :2] * image_scale,
                                                avatar_width, camera_to_avatar)
                    palm_fit = (fit_image_palm(raw[f"{side}_hand_normalized"][t, :, :2] * image_scale,
                                               raw["pose_normalized"][t, :, :2] * image_scale,
                                               avatar_width, camera_to_avatar, rig[side], previous_delta)
                                if points is not None else None)
                    if palm_fit is not None:
                        previous_delta = palm_fit[1]
                    calculated = (retarget_frame(points, np.eye(3), palm_fit[0],
                                                 motion[f"{side}_upper_arm_local_quat"][t],
                                                 motion[f"{side}_lower_arm_local_quat"][t], rig[side], side)
                                  if palm_fit is not None else None)
                elif wrist_accepted:
                    calculated = retarget_frame(raw[f"{side}_hand_world"][t, :, :3],
                                               orientation[f"{side}_world_to_avatar_rotation"][t],
                                               orientation[f"{side}_palm_basis_avatar"][t],
                                               motion[f"{side}_upper_arm_local_quat"][t],
                                               motion[f"{side}_lower_arm_local_quat"][t], rig[side], side)
                elif local_finger_fallback and raw[f"{side}_hand_valid"][t]:
                    calculated = retarget_local_fingers(raw[f"{side}_hand_world"][t, :, :3],
                                                       motion[f"{side}_upper_arm_local_quat"][t],
                                                       motion[f"{side}_lower_arm_local_quat"][t], rig[side], side)
                else:
                    continue
                if calculated is None:
                    continue
                frame_tracks, error = calculated
                for name, quat in frame_tracks.items():
                    tracks[name][t] = quat
                valid[side][t] = image_aligned or wrist_accepted
                finger_valid[side][t] = True
                max_direction_error.append(error)
        for name, values in tracks.items():
            tracks[name] = sign_continuity(values)
        output = {"timestamps_ms": times,
                  "pipeline_version": np.array("2.2_image_aligned_candidate" if image_aligned else
                                               "2.1_local_finger_fallback_candidate" if local_finger_fallback
                                               else "2.0_hand_retarget_candidate"),
                  **{f"{side}_valid": valid[side] for side in valid}, **tracks}
        if local_finger_fallback or image_aligned:
            output.update({f"{side}_finger_valid": finger_valid[side] for side in finger_valid})
        row = {"gloss": landmark_path.parent.name, "video": landmark_path.stem.removesuffix("_landmarks"),
               "frames": len(times), "max_direction_error_deg": max(max_direction_error) if max_direction_error else None}
        for side in ("left", "right"):
            jumps = [quat_angle_degrees(tracks[f"{side}Hand"][t-1], tracks[f"{side}Hand"][t])
                     for t in range(1, len(times)) if valid[side][t-1] and valid[side][t]]
            row[f"{side}_retargeted_frames"] = int(valid[side].sum())
            if local_finger_fallback or image_aligned:
                row[f"{side}_finger_frames"] = int(finger_valid[side].sum())
            row[f"{side}_wrist_rotation_jump_p95_deg"] = float(np.percentile(jumps, 95)) if jumps else None
            row[f"{side}_wrist_rotation_jumps_over_60_deg"] = sum(jump > 60 for jump in jumps)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            with np.load(output_path, allow_pickle=False) as existing:
                if set(existing.files) != set(output) or any(not np.array_equal(existing[key], value, equal_nan=True)
                                                             for key, value in output.items() if value.dtype.kind in "fc"):
                    raise ValueError(f"Existing hand retarget output differs: {output_path}")
            row["status"] = "existing_verified"
        else:
            np.savez_compressed(output_path, **output)
            row["status"] = "created"
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    parser.add_argument("--landmark-root", type=Path, action="append", default=[])
    parser.add_argument("--motion-root", type=Path, action="append", default=[])
    parser.add_argument("--orientation-root", type=Path, default=Path("data/processed/hand_orientation_v2_corrected"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/hand_retarget_v2_corrected"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/hand_retarget_v2_corrected"))
    parser.add_argument("--local-finger-fallback", action="store_true")
    parser.add_argument("--image-aligned", action="store_true",
                        help="Retarget from visible hand pixels with estimated camera depth")
    args = parser.parse_args()
    roots = args.landmark_root or [Path("data/landmarks_v2_corrected")]
    motions = args.motion_root or [Path("data/processed/motion_v2_corrected")]
    rig = inspect_rig(args.avatar)
    rows = []
    for root in roots:
        for landmark in sorted(root.glob("*/*_landmarks.npz")):
            gloss = landmark.parent.name
            video = landmark.stem.removesuffix("_landmarks")
            candidates = [motion_root / gloss / f"{video}_motion_v2.npz" for motion_root in motions]
            motion = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            orientation = args.orientation_root / gloss / f"{video}_hand_orientation_v2.npz"
            output = args.output_root / gloss / f"{video}_hand_retarget_v2.npz"
            try:
                row = process(landmark, motion, orientation, rig, output,
                              args.local_finger_fallback, args.image_aligned)
                row["error"] = ""
                print(row["status"].upper(), landmark)
            except (OSError, ValueError, KeyError) as exc:
                row = {"gloss": gloss, "video": video, "error": str(exc)}
                print("ERROR", landmark, exc)
            rows.append(row)
    args.report_root.mkdir(parents=True, exist_ok=True)
    (args.report_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
