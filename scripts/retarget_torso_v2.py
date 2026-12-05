#!/usr/bin/env python3
"""Candidate chest rotation with arm targets rotated and head motion compensated."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.rotation_math import matrix_to_quat, pure_rotation, quat_to_matrix, sign_continuity
from scripts.inspect_vrm_rest_pose import get_world_transform, load_gltf


def inspect_rig(path):
    gltf = load_gltf(path)
    nodes = gltf["nodes"]
    bones = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    parents = {child: parent for parent, node in enumerate(nodes) for child in node.get("children", [])}
    cache = {}
    def world(index):
        return get_world_transform(index, nodes, parents, cache)
    chest = bones["chest"]["node"]
    head = bones["head"]["node"]
    return {"chest_rest_world": pure_rotation(world(chest)),
            "chest_parent_rest_world": pure_rotation(world(parents[chest])),
            "chest_rest_position": world(chest)[:3, 3],
            "head_parent_rest_world": pure_rotation(world(parents[head]))}


def retarget_frame(delta, head_local, arms, rig):
    if not np.isfinite(delta).all():
        return None
    chest_local = rig["chest_parent_rest_world"].T @ delta @ rig["chest_rest_world"]
    origin = rig["chest_rest_position"]
    rotated_arms = {side: origin + (points - origin) @ delta.T if np.isfinite(points).all()
                    else np.full_like(points, np.nan) for side, points in arms.items()}
    if np.isfinite(head_local).all():
        parent = rig["head_parent_rest_world"]
        adjusted_head = parent.T @ delta.T @ parent @ quat_to_matrix(head_local)
        head_quat = matrix_to_quat(adjusted_head)
    else:
        head_quat = np.full(4, np.nan)
    return matrix_to_quat(chest_local), head_quat, rotated_arms


def process(motion_path, nonmanual_path, rig, output_path):
    with np.load(motion_path, allow_pickle=False) as motion, np.load(nonmanual_path, allow_pickle=False) as nonmanual:
        times = motion["timestamps_ms"]
        if not np.array_equal(times, nonmanual["timestamps_ms"]):
            raise ValueError("Motion and nonmanual timestamps differ")
        frames = len(times)
        chest = np.full((frames, 4), np.nan, np.float32)
        head = np.full((frames, 4), np.nan, np.float32)
        arms = {side: np.full((frames, 3, 3), np.nan, np.float32) for side in ("left", "right")}
        valid = np.zeros(frames, bool)
        for t in range(frames):
            result = retarget_frame(nonmanual["torso_avatar_delta_candidate"][t],
                                    nonmanual["head_local_quat_candidate"][t],
                                    {side: motion[f"{side}_avatar_arm_targets"][t] for side in arms}, rig)
            if result is None:
                continue
            chest[t], head[t], rotated = result
            for side in arms:
                arms[side][t] = rotated[side]
            valid[t] = True
        chest = sign_continuity(chest)
        head = sign_continuity(head)
        output = {"timestamps_ms": times, "chest_local_quat_candidate": chest,
                  "head_local_quat_with_torso": head, "torso_valid": valid,
                  "torso_avatar_delta": nonmanual["torso_avatar_delta_candidate"],
                  "chest_rest_position": rig["chest_rest_position"].astype(np.float32),
                  **{f"{side}_arm_targets_world_torso": arms[side] for side in arms},
                  "pipeline_version": np.array("2.0_torso_retarget_candidate")}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as stored:
            if set(stored.files) != set(output) or any(
                not np.array_equal(stored[key], value, equal_nan=True) if value.dtype.kind in "fc"
                else not np.array_equal(stored[key], value)
                for key, value in output.items()
            ):
                raise ValueError(f"Existing torso output differs: {output_path}")
        status = "existing_verified"
    else:
        np.savez_compressed(output_path, **output)
        status = "created"
    return {"gloss": motion_path.parent.name, "video": motion_path.stem.removesuffix("_motion_v2"),
            "frames": frames, "torso_valid_frames": int(valid.sum()),
            "head_valid_frames": int(np.isfinite(head).all(axis=1).sum()), "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, default=Path("data/processed/motion_v2_corrected"))
    parser.add_argument("--nonmanual-root", type=Path, default=Path("data/processed/nonmanual_v2"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/torso_retarget_v2"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/torso_retarget_v2"))
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    args = parser.parse_args()
    rig = inspect_rig(args.avatar)
    rows = []
    for nonmanual in sorted(args.nonmanual_root.glob("*/*_nonmanual_v2.npz")):
        gloss = nonmanual.parent.name
        video = nonmanual.stem.removesuffix("_nonmanual_v2")
        motion = args.motion_root / gloss / f"{video}_motion_v2.npz"
        output = args.output_root / gloss / f"{video}_torso_retarget_v2.npz"
        try:
            row = process(motion, nonmanual, rig, output)
            row["error"] = ""
            print(row["status"].upper(), nonmanual)
        except (OSError, ValueError, KeyError) as exc:
            row = {"gloss": gloss, "video": video, "error": str(exc)}
            print("ERROR", nonmanual, exc)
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
