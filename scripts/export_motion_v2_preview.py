#!/usr/bin/env python3
"""Export one v2 recording for synchronized source-video and VRM review."""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np


def export(input_file: Path, public_root: Path, hand_retarget: Path | None = None,
           nonmanual: Path | None = None, torso_retarget: Path | None = None,
           min_hand_valid_rate: float = 0.0, link_video: bool = False) -> Path:
    input_file = Path(input_file)
    with np.load(input_file, allow_pickle=False) as data:
        if str(data["pipeline_version"]) != "2.0":
            raise ValueError("Expected a motion v2 file")
        gloss = str(data["gloss"])
        video = input_file.stem.removesuffix("_motion_v2")
        if not all(re.fullmatch(r"[A-Za-z0-9_-]+", part) for part in (gloss, video)):
            raise ValueError("Gloss and video names must be safe URL path components")
        source = Path(str(data["source_video"]))
        if not source.is_file():
            raise FileNotFoundError(f"Source video unavailable: {source}")
        timestamps_ms = data["timestamps_ms"].copy()
        times = (timestamps_ms.astype(float) - float(timestamps_ms[0])) / 1000
        tracks = {}
        arms = {}
        for side in ("left", "right"):
            for bone, key in (("UpperArm", "upper_arm"), ("LowerArm", "lower_arm")):
                quats = data[f"{side}_{key}_local_quat"]
                tracks[f"{side}{bone}"] = [q.astype(float).tolist() if np.isfinite(q).all() else None for q in quats]
            targets = data[f"{side}_avatar_arm_targets"]
            valid = data[f"{side}_wrist_usable"]
            arms[side] = [frame.astype(float).tolist() if valid[i] and np.isfinite(frame).all() else None
                          for i, frame in enumerate(targets)]
    if hand_retarget is not None:
        with np.load(hand_retarget, allow_pickle=False) as hands:
            if not np.array_equal(hands["timestamps_ms"], timestamps_ms):
                raise ValueError("Hand retarget timestamps differ from arm motion")
            suppressed = [side for side in ("left", "right")
                          if float(np.mean(hands[f"{side}_valid"])) < min_hand_valid_rate]
            for key in hands.files:
                if key.endswith("_valid") or key in ("timestamps_ms", "pipeline_version"):
                    continue
                if not key.startswith(("left", "right")) or hands[key].shape != (len(times), 4):
                    continue
                if any(key == f"{side}Hand" for side in suppressed):
                    continue
                tracks[key] = [q.astype(float).tolist() if np.isfinite(q).all() else None for q in hands[key]]
            orientation = {side: (hands[f"{side}_valid"].astype(bool).tolist() if side not in suppressed
                                  else [False] * len(times)) for side in ("left", "right")}
            fingers = {side: hands[f"{side}_finger_valid"].astype(bool).tolist()
                       if f"{side}_finger_valid" in hands else hands[f"{side}_valid"].astype(bool).tolist()
                       for side in ("left", "right")}
    else:
        orientation = None
        fingers = None
        suppressed = []
    if nonmanual is not None:
        with np.load(nonmanual, allow_pickle=False) as data:
            if not np.array_equal(data["timestamps_ms"], timestamps_ms):
                raise ValueError("Nonmanual timestamps differ from arm motion")
            head = data["head_local_quat_candidate"]
            tracks["head"] = [q.astype(float).tolist() if np.isfinite(q).all() else None for q in head]
            face_detected = data["face_detected"].astype(bool).tolist()
    else:
        face_detected = None
    if torso_retarget is not None:
        with np.load(torso_retarget, allow_pickle=False) as data:
            if not np.array_equal(data["timestamps_ms"], timestamps_ms):
                raise ValueError("Torso retarget timestamps differ from arm motion")
            for bone, key in (("chest", "chest_local_quat_candidate"),
                              ("head", "head_local_quat_with_torso")):
                values = data[key]
                tracks[bone] = [q.astype(float).tolist() if np.isfinite(q).all() else None for q in values]
            for side in ("left", "right"):
                values = data[f"{side}_arm_targets_world_torso"]
                arms[side] = [frame.astype(float).tolist() if np.isfinite(frame).all() else None for frame in values]
    destination = Path(public_root) / gloss / video
    destination.mkdir(parents=True, exist_ok=True)
    status = ("v2_candidate_torso_hands_head" if torso_retarget else "v2_candidate_hands_head" if nonmanual
              else "v2_candidate_hands" if hand_retarget else "v2_arms_only_unverified_orientation")
    motion = {"format": "vrm_raw_local_quaternions_v1", "status": status,
              "times": times.tolist(), "tracks": tracks}
    debug = {"times": times.tolist(), "arms": arms, "hand_orientation_valid": orientation,
             "finger_shape_valid": fingers,
             "hand_suppressed": suppressed,
             "face_detected": face_detected}
    (destination / "motion.json").write_text(json.dumps(motion), encoding="utf-8")
    (destination / "ik_debug.json").write_text(json.dumps(debug), encoding="utf-8")
    video_output = destination / "source.mp4"
    if link_video and not video_output.exists():
        os.link(source, video_output)
    elif not video_output.exists() or not link_video:
        shutil.copyfile(source, video_output)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, default=Path("frontend/public/previews"))
    parser.add_argument("--hand-retarget", type=Path)
    parser.add_argument("--nonmanual", type=Path)
    parser.add_argument("--torso-retarget", type=Path)
    parser.add_argument("--min-hand-valid-rate", type=float, default=0.0)
    parser.add_argument("--link-video", action="store_true",
                        help="Use a same-volume hard link instead of copying source video")
    args = parser.parse_args()
    if not 0 <= args.min_hand_valid_rate <= 1:
        parser.error("--min-hand-valid-rate must be between 0 and 1")
    print("Preview:", export(args.input, args.public_root, args.hand_retarget,
                              args.nonmanual, args.torso_retarget, args.min_hand_valid_rate,
                              args.link_video))


if __name__ == "__main__":
    main()
