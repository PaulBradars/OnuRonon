#!/usr/bin/env python3
"""Fit an ExMR BVH skeleton directly to the VRM avatar, without source video."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.inspect_vrm_rest_pose import get_world_transform, load_gltf, local_transform
from src.rotation_math import matrix_to_quat, pure_rotation, sign_continuity


BODY_BONES = {
    "hips": "pelvis", "spine": "spine1", "chest": "spine2", "upperChest": "spine3",
    "neck": "neck", "head": "head",
}
for _side in ("left", "right"):
    BODY_BONES.update({
        f"{_side}UpperLeg": f"{_side}_hip", f"{_side}LowerLeg": f"{_side}_knee",
        f"{_side}Foot": f"{_side}_ankle", f"{_side}Toes": f"{_side}_foot",
        f"{_side}Shoulder": f"{_side}_collar", f"{_side}UpperArm": f"{_side}_shoulder",
        f"{_side}LowerArm": f"{_side}_elbow", f"{_side}Hand": f"{_side}_wrist",
    })
    for _source, _target in (("thumb", "Thumb"), ("index", "Index"),
                             ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Little")):
        _parts = ("Metacarpal", "Proximal", "Distal") if _target == "Thumb" else (
            "Proximal", "Intermediate", "Distal")
        for _number, _part in enumerate(_parts, 1):
            BODY_BONES[f"{_side}{_target}{_part}"] = f"{_side}_{_source}{_number}"


def parse_bvh(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    nodes = {}
    order = []
    stack = []
    pending = None
    channel_count = 0
    motion_at = None
    for line_number, raw in enumerate(lines):
        line = raw.strip()
        if line == "MOTION":
            motion_at = line_number
            break
        if line.startswith(("ROOT ", "JOINT ")):
            pending = line.split(maxsplit=1)[1]
            nodes[pending] = {"parent": stack[-1] if stack else None,
                              "offset": np.zeros(3), "channels": [], "channel_start": channel_count}
            order.append(pending)
        elif line == "End Site":
            pending = None
        elif line == "{":
            stack.append(pending)
        elif line == "}":
            stack.pop()
        elif line.startswith("OFFSET ") and stack and stack[-1] is not None:
            nodes[stack[-1]]["offset"] = np.array([float(value) for value in line.split()[1:]]) / 100
        elif line.startswith("CHANNELS ") and stack and stack[-1] is not None:
            count = int(line.split()[1])
            channels = line.split()[2:]
            if len(channels) != count:
                raise ValueError("BVH channel count mismatch")
            nodes[stack[-1]]["channels"] = channels
            nodes[stack[-1]]["channel_start"] = channel_count
            channel_count += count
    if motion_at is None or motion_at + 2 >= len(lines):
        raise ValueError("Missing BVH motion")
    frames = int(re.fullmatch(r"Frames:\s*(\d+)", lines[motion_at + 1].strip()).group(1))
    frame_time = float(re.fullmatch(r"Frame Time:\s*([\d.]+)", lines[motion_at + 2].strip()).group(1))
    values = np.array([[float(value) for value in line.split()]
                       for line in lines[motion_at + 3:] if line.strip()], dtype=float)
    if values.shape != (frames, channel_count):
        raise ValueError(f"BVH expected {(frames, channel_count)} values, found {values.shape}")
    return nodes, order, values, frame_time


def rotation_tracks(nodes, order, values):
    identity = np.eye(3)
    world = {}
    for name in order:
        info = nodes[name]
        start = info["channel_start"]
        channels = info["channels"]
        angles = values[:, start:start + len(channels)]
        local = []
        for frame in angles:
            rotation = identity.copy()
            for channel, value in zip(channels, frame):
                if channel.endswith("rotation"):
                    axis = channel[0].lower()
                    rotation = rotation @ Rotation.from_euler(axis, value, degrees=True).as_matrix()
            local.append(rotation)
        local = np.stack(local)
        parent = info["parent"]
        world[name] = local if parent is None else world[parent] @ local
    return world


def rest_positions(nodes, order):
    result = {}
    for name in order:
        parent = nodes[name]["parent"]
        result[name] = nodes[name]["offset"] + (result[parent] if parent is not None else 0)
    return result


def root_positions(nodes, values):
    root = nodes["pelvis"]
    rows = values[:, root["channel_start"]:root["channel_start"] + len(root["channels"])]
    return np.column_stack([rows[:, root["channels"].index(f"{axis}position")]
                            for axis in "XYZ"]) / 100


def retarget_bvh(bvh_path, amass_path, results_path, avatar_path):
    source_nodes, order, values, frame_time = parse_bvh(bvh_path)
    world = rotation_tracks(source_nodes, order, values)
    root_motion = root_positions(source_nodes, values)
    with np.load(amass_path, allow_pickle=False) as amass, np.load(results_path, allow_pickle=False) as results:
        frames = len(values)
        if len(amass["poses"]) != frames or len(results["joints_global"]) != frames:
            raise ValueError("BVH, AMASS, and ExMR results have different frame counts")
        if abs(1 / frame_time - float(results["fps"])) > 0.2:
            raise ValueError("BVH and ExMR frame rates differ")
        hand_pose = np.concatenate((results["smplx_global_left_hand_pose"],
                                    results["smplx_global_right_hand_pose"]), axis=1)
        if not (np.allclose(amass["pose_body"], results["smplx_global_body_pose"], atol=1e-5)
                and np.allclose(amass["pose_hand"], hand_pose, atol=1e-5)):
            raise ValueError("AMASS and ExMR results contain different body or hand poses")
        names = [str(name) for name in results["joint_names"]]
        positions = {}
        for name in order:
            parent = source_nodes[name]["parent"]
            offset = source_nodes[name]["offset"]
            positions[name] = (root_motion + offset if parent is None else
                               positions[parent] + np.einsum("tij,j->ti", world[parent], offset))
            if name in names and np.max(np.linalg.norm(
                    positions[name] - results["joints_global"][:, names.index(name)], axis=1)) > 0.005:
                raise ValueError(f"BVH joint {name} does not match ExMR results")
    gltf = load_gltf(avatar_path)
    avatar_nodes = gltf["nodes"]
    bones = {name: entry["node"] for name, entry in
             gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].items() if "node" in entry}
    parents = {child: parent for parent, node in enumerate(avatar_nodes)
               for child in node.get("children", [])}
    missing = [source for target, source in BODY_BONES.items() if target in bones and source not in world]
    if missing:
        raise ValueError(f"BVH missing mapped bones: {missing}")
    rest_cache = {}
    rest_world = {index: pure_rotation(get_world_transform(index, avatar_nodes, parents, rest_cache))
                  for index in set(bones.values()) | set(parents.values())}
    mapped_by_node = {bones[target]: source for target, source in BODY_BONES.items() if target in bones}

    def ancestor_delta(index, frame):
        current = index
        while current is not None:
            if current in mapped_by_node:
                return world[mapped_by_node[current]][frame]
            current = parents.get(current)
        return np.eye(3)

    tracks = {}
    for target, source in BODY_BONES.items():
        if target not in bones:
            continue
        node = bones[target]
        parent = parents.get(node)
        rest = rest_world[node]
        parent_rest = rest_world[parent] if parent is not None else np.eye(3)
        quats = []
        for frame in range(len(values)):
            desired_world = world[source][frame] @ rest
            desired_parent = ancestor_delta(parent, frame) @ parent_rest
            quats.append(matrix_to_quat(desired_parent.T @ desired_world))
        tracks[target] = [q.tolist() for q in sign_continuity(np.stack(quats))]

    source_rest = rest_positions(source_nodes, order)
    avatar_height = (get_world_transform(bones["head"], avatar_nodes, parents, rest_cache)[1, 3]
                     - get_world_transform(bones["leftFoot"], avatar_nodes, parents, rest_cache)[1, 3])
    source_height = source_rest["head"][1] - source_rest["left_ankle"][1]
    scale = avatar_height / source_height
    displacement = (root_motion - root_motion[0]) * scale
    hips = bones["hips"]
    hips_parent = parents.get(hips)
    hips_rest_local = local_transform(avatar_nodes[hips])[:3, 3]
    parent_rotation = rest_world[hips_parent] if hips_parent is not None else np.eye(3)
    hips_positions = hips_rest_local + displacement @ parent_rotation
    times = (np.arange(len(values)) * frame_time).tolist()
    motion = {"format": "vrm_raw_local_quaternions_v1", "status": "exmr_bvh_full_avatar_candidate",
              "times": times, "tracks": tracks,
              "positions": {"hips": hips_positions.tolist()}}
    debug = {"times": times, "arms": {side: [None] * len(values) for side in ("left", "right")},
             "hand_orientation_valid": {side: [True] * len(values) for side in ("left", "right")},
             "finger_shape_valid": {side: [True] * len(values) for side in ("left", "right")},
             "hand_suppressed": [], "face_detected": None, "model": "ExMR BVH/AMASS",
             "source_video_used": False, "root_translation_scale": scale}
    return motion, debug


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bvh", type=Path, required=True)
    parser.add_argument("--amass", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    parser.add_argument("--name", default="LOVE/video02")
    parser.add_argument("--public-root", type=Path, default=Path("frontend/public/previews_exmr_avatar_only_v8"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", args.name):
        parser.error("--name must be GLOSS/videoID")
    motion, debug = retarget_bvh(args.bvh, args.amass, args.results, args.avatar)
    destination = args.public_root / args.name
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "motion.json").write_text(json.dumps(motion), encoding="utf-8")
    (destination / "ik_debug.json").write_text(json.dumps(debug), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
