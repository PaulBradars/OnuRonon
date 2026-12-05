#!/usr/bin/env python3
"""Retarget one official ExMR results.npz to this project's VRM review format.

ExMR predicts SMPL-X camera-space joints. This importer uses their 3D geometry,
not MediaPipe landmarks or the v5 temporal patch. Review camera alignment and
sign meaning before treating the result as training data.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_vrm_arm_rotations import generate_arm_rotations, inspect_avatar  # noqa: E402
from retarget_hands_v2 import inspect_rig, retarget_frame  # noqa: E402
from src.projection_alignment import palm_basis  # noqa: E402
from src.rotation_math import sign_continuity  # noqa: E402


BODY = {"left": ("left_shoulder", "left_elbow", "left_wrist"),
        "right": ("right_shoulder", "right_elbow", "right_wrist")}
FINGER_START = {"index": 5, "middle": 9, "ring": 13, "pinky": 17, "thumb": 1}
FINGER_BASE_INDEX = {"left": {"index": 25, "middle": 28, "pinky": 31, "ring": 34, "thumb": 37},
                     "right": {"index": 40, "middle": 43, "pinky": 46, "ring": 49, "thumb": 52}}
TIP_INDEX = {"left": {"thumb": 66, "index": 67, "middle": 68, "ring": 69, "pinky": 70},
             "right": {"thumb": 71, "index": 72, "middle": 73, "ring": 74, "pinky": 75}}
CAMERA_TO_AVATAR = np.diag([1.0, -1.0, -1.0])


def hand_points(joints, side, names):
    wrist_index = names.index(f"{side}_wrist")
    result = np.zeros((len(joints), 21, 3), dtype=float)
    result[:, 0] = joints[:, wrist_index]
    for finger, start in FINGER_START.items():
        for segment in range(3):
            name = f"{side}_{finger}{segment + 1}"
            index = names.index(name) if name in names else FINGER_BASE_INDEX[side][finger] + segment
            result[:, start + segment] = joints[:, index]
        result[:, start + 3] = joints[:, TIP_INDEX[side][finger]]
    return result


def retarget(joints, names, fps, avatar_path, coordinate_to_avatar=CAMERA_TO_AVATAR,
             status="exmr_v6_retarget_candidate"):
    if joints.ndim != 3 or joints.shape[1:] != (76, 3) or not np.isfinite(joints).all():
        raise ValueError("Expected finite ExMR joints with shape (frames, 76, 3)")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid ExMR frame rate")
    if not all(name in names for triplet in BODY.values() for name in triplet):
        raise ValueError("ExMR results lack shoulder, elbow, or wrist joint names")
    arm_rig = inspect_avatar(avatar_path)
    hand_rig = inspect_rig(avatar_path)
    left_shoulder = joints[:, names.index("left_shoulder")]
    right_shoulder = joints[:, names.index("right_shoulder")]
    source_mid = (left_shoulder + right_shoulder) / 2
    source_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1)
    avatar_mid = (arm_rig["left"]["rest_upper_position"] + arm_rig["right"]["rest_upper_position"]) / 2
    avatar_width = np.linalg.norm(arm_rig["left"]["rest_upper_position"] - arm_rig["right"]["rest_upper_position"])
    scale = avatar_width / float(np.median(source_width))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid shoulder scale")
    origin = np.median(source_mid[:min(10, len(joints))], axis=0)
    avatar_joints = (joints - origin) @ coordinate_to_avatar.T * scale + avatar_mid
    tracks = {}
    debug_arms = {}
    orientation = {}
    fingers = {}
    for side, body_names in BODY.items():
        observed = avatar_joints[:, [names.index(name) for name in body_names]]
        upper_direction = observed[:, 1] - observed[:, 0]
        lower_direction = observed[:, 2] - observed[:, 1]
        upper_direction /= np.linalg.norm(upper_direction, axis=1, keepdims=True)
        lower_direction /= np.linalg.norm(lower_direction, axis=1, keepdims=True)
        shoulder = np.broadcast_to(arm_rig[side]["rest_upper_position"], observed[:, 0].shape)
        elbow = shoulder + upper_direction * arm_rig[side]["upper_length"]
        wrist = elbow + lower_direction * arm_rig[side]["forearm_length"]
        targets = np.stack((shoulder, elbow, wrist), axis=1)
        valid = np.isfinite(targets).all(axis=(1, 2))
        rotations = generate_arm_rotations(targets, valid, arm_rig[side])
        upper, lower = rotations["upper"], rotations["lower"]
        tracks[f"{side}UpperArm"] = upper
        tracks[f"{side}LowerArm"] = lower
        debug_arms[side] = targets
        source_hand = hand_points(avatar_joints, side, names)
        hand_tracks = {f"{side}Hand": np.full((len(joints), 4), np.nan, np.float32)}
        accepted = np.zeros(len(joints), bool)
        for frame in range(len(joints)):
            basis = palm_basis(source_hand[frame])
            if basis is None:
                continue
            fitted = retarget_frame(source_hand[frame], np.eye(3), basis, upper[frame], lower[frame],
                                    hand_rig[side], side)
            if fitted is None:
                continue
            values, _ = fitted
            for name, quat in values.items():
                hand_tracks.setdefault(name, np.full((len(joints), 4), np.nan, np.float32))[frame] = quat
            accepted[frame] = True
        tracks.update({name: sign_continuity(values) for name, values in hand_tracks.items()})
        orientation[side] = accepted.tolist()
        fingers[side] = accepted.tolist()
    serialized = {name: [frame.astype(float).tolist() if np.isfinite(frame).all() else None
                         for frame in values] for name, values in tracks.items()}
    times = (np.arange(len(joints)) / fps).tolist()
    motion = {"format": "vrm_raw_local_quaternions_v1", "status": status,
              "times": times, "tracks": serialized}
    debug = {"times": times,
             "arms": {side: targets.astype(float).tolist() for side, targets in debug_arms.items()},
             "hand_orientation_valid": orientation, "finger_shape_valid": fingers,
             "hand_suppressed": [], "face_detected": None,
             "model": "ExMR", "coordinate_to_avatar": coordinate_to_avatar.tolist(), "shoulder_scale": scale}
    return motion, debug


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Official ExMR results.npz")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    parser.add_argument("--public-root", type=Path, default=Path("frontend/public/previews_exmr_v6"))
    args = parser.parse_args()
    if not args.video.is_file() or not args.results.is_file():
        parser.error("Video and ExMR results.npz must exist")
    with np.load(args.results, allow_pickle=False) as data:
        motion, debug = retarget(data["joints_incam"], [str(name) for name in data["joint_names"]],
                                 float(data["fps"]), args.avatar)
    destination = args.public_root / args.video.parent.name / args.video.stem
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "motion.json").write_text(json.dumps(motion), encoding="utf-8")
    (destination / "ik_debug.json").write_text(json.dumps(debug), encoding="utf-8")
    video_copy = destination / "source.mp4"
    if not video_copy.exists():
        try:
            os.link(args.video, video_copy)
        except OSError:
            shutil.copyfile(args.video, video_copy)
    print(destination)


if __name__ == "__main__":
    main()
