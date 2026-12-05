#!/usr/bin/env python3
"""Check emitted VRM local rotations through the actual glTF hierarchy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.projection_alignment import angle_degrees
from src.rotation_math import pure_rotation, quat_to_matrix
from scripts.inspect_vrm_rest_pose import load_gltf, local_transform, get_world_transform


def hierarchy(path):
    gltf = load_gltf(path)
    nodes = gltf["nodes"]
    bones = {name: entry["node"] for name, entry in
             gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items() if "node" in entry}
    parents = {child: parent for parent, node in enumerate(nodes) for child in node.get("children", [])}
    return nodes, bones, parents


def world_transform(index, nodes, parents, overrides, cache):
    if index in cache:
        return cache[index]
    node = nodes[index]
    if index in overrides:
        node = {**node, "rotation": overrides[index].tolist()}
        node.pop("matrix", None)
    local = local_transform(node)
    parent = parents.get(index)
    result = local if parent is None else world_transform(parent, nodes, parents, overrides, cache) @ local
    cache[index] = result
    return result


def process(motion_path, torso_path, nonmanual_path, rig):
    nodes, bones, parents = rig
    with np.load(motion_path, allow_pickle=False) as motion, np.load(torso_path, allow_pickle=False) as torso, \
         np.load(nonmanual_path, allow_pickle=False) as nonmanual:
        times = motion["timestamps_ms"]
        if not np.array_equal(times, torso["timestamps_ms"]) or not np.array_equal(times, nonmanual["timestamps_ms"]):
            raise ValueError("Timestamp mismatch")
        errors = {f"{side}_{joint}": [] for side in ("left", "right") for joint in ("elbow", "wrist")}
        head_errors = []
        rest_cache = {}
        head_parent_rest = pure_rotation(get_world_transform(parents[bones["head"]], nodes, parents, rest_cache))
        for t in range(len(times)):
            if not torso["torso_valid"][t]:
                continue
            overrides = {bones["chest"]: torso["chest_local_quat_candidate"][t]}
            for side in ("left", "right"):
                for suffix, key in (("UpperArm", "upper_arm"), ("LowerArm", "lower_arm")):
                    quat = motion[f"{side}_{key}_local_quat"][t]
                    if np.isfinite(quat).all():
                        overrides[bones[f"{side}{suffix}"]] = quat
            head = torso["head_local_quat_with_torso"][t]
            if np.isfinite(head).all():
                overrides[bones["head"]] = head
            cache = {}
            for side in ("left", "right"):
                target = torso[f"{side}_arm_targets_world_torso"][t]
                if not np.isfinite(target).all() or bones[f"{side}UpperArm"] not in overrides:
                    continue
                elbow = world_transform(bones[f"{side}LowerArm"], nodes, parents, overrides, cache)[:3, 3]
                wrist = world_transform(bones[f"{side}Hand"], nodes, parents, overrides, cache)[:3, 3]
                errors[f"{side}_elbow"].append(float(np.linalg.norm(elbow - target[1])))
                errors[f"{side}_wrist"].append(float(np.linalg.norm(wrist - target[2])))
            reference_head = nonmanual["head_local_quat_candidate"][t]
            if np.isfinite(reference_head).all() and np.isfinite(head).all():
                expected = head_parent_rest @ quat_to_matrix(reference_head)
                actual = pure_rotation(world_transform(bones["head"], nodes, parents, overrides, cache))
                head_errors.append(angle_degrees(expected, actual))
    row = {"gloss": motion_path.parent.name, "video": motion_path.stem.removesuffix("_motion_v2"),
           "frames": len(times), "head_orientation_error_max_deg": max(head_errors) if head_errors else None}
    for key, values in errors.items():
        row[f"{key}_frames"] = len(values)
        row[f"{key}_error_mean_cm"] = float(np.mean(values) * 100) if values else None
        row[f"{key}_error_max_cm"] = float(np.max(values) * 100) if values else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, default=Path("data/processed/motion_v2_corrected"))
    parser.add_argument("--torso-root", type=Path, default=Path("data/processed/torso_retarget_v2"))
    parser.add_argument("--nonmanual-root", type=Path, default=Path("data/processed/nonmanual_v2"))
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/fk_torso_v2"))
    args = parser.parse_args()
    rig = hierarchy(args.avatar)
    rows = []
    for torso in sorted(args.torso_root.glob("*/*_torso_retarget_v2.npz")):
        gloss = torso.parent.name
        video = torso.stem.removesuffix("_torso_retarget_v2")
        motion = args.motion_root / gloss / f"{video}_motion_v2.npz"
        nonmanual = args.nonmanual_root / gloss / f"{video}_nonmanual_v2.npz"
        try:
            row = process(motion, torso, nonmanual, rig)
            row["error"] = ""
            print("OK", torso)
        except (OSError, ValueError, KeyError) as exc:
            row = {"gloss": gloss, "video": video, "error": str(exc)}
            print("ERROR", torso, exc)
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
