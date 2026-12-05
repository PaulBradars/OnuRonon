
from pathlib import Path
import argparse
import json
import struct

import numpy as np


BODY_BONES = [
    "hips", "spine", "chest", "upperChest",
    "neck", "head",
    "leftShoulder", "leftUpperArm",
    "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm",
    "rightLowerArm", "rightHand",
]


def load_gltf(path):
    with open(path, "rb") as f:
        header = f.read(12)
        magic, version, length = struct.unpack(
            "<4sII", header
        )

        if magic != b"glTF" or version != 2:
            raise ValueError("Invalid GLB/VRM 2.0 file")

        chunk_length, chunk_type = struct.unpack(
            "<I4s", f.read(8)
        )

        if chunk_type != b"JSON":
            raise ValueError("JSON chunk not found")

        return json.loads(
            f.read(chunk_length).decode("utf-8")
        )


def quaternion_to_matrix(q):
    x, y, z, w = q

    n = x*x + y*y + z*z + w*w

    if n < 1e-12:
        return np.eye(4)

    s = 2.0 / n

    xx, yy, zz = x*x*s, y*y*s, z*z*s
    xy, xz, yz = x*y*s, x*z*s, y*z*s
    wx, wy, wz = w*x*s, w*y*s, w*z*s

    R = np.array([
        [1-(yy+zz), xy-wz, xz+wy, 0],
        [xy+wz, 1-(xx+zz), yz-wx, 0],
        [xz-wy, yz+wx, 1-(xx+yy), 0],
        [0, 0, 0, 1]
    ])

    return R


def local_transform(node):
    if "matrix" in node:
        return np.array(
            node["matrix"]
        ).reshape(4, 4).T

    translation = node.get(
        "translation", [0, 0, 0]
    )
    rotation = node.get(
        "rotation", [0, 0, 0, 1]
    )
    scale = node.get(
        "scale", [1, 1, 1]
    )

    T = np.eye(4)
    T[:3, 3] = translation

    R = quaternion_to_matrix(rotation)

    S = np.diag([*scale, 1])

    return T @ R @ S


def get_world_transform(
    index, nodes, parents, cache
):
    if index in cache:
        return cache[index]

    local = local_transform(nodes[index])
    parent = parents.get(index)

    if parent is None:
        world = local
    else:
        world = (
            get_world_transform(
                parent, nodes, parents, cache
            ) @ local
        )

    cache[index] = world
    return world


def main(path):
    gltf = load_gltf(path)

    nodes = gltf["nodes"]

    bones = (
        gltf["extensions"]["VRMC_vrm"]
        ["humanoid"]["humanBones"]
    )

    mapping = {
        name: value["node"]
        for name, value in bones.items()
        if "node" in value
    }

    parents = {}

    for parent_idx, node in enumerate(nodes):
        for child_idx in node.get("children", []):
            parents[child_idx] = parent_idx

    cache = {}

    print("\nVRM REST-POSE INSPECTION")
    print("=" * 65)

    positions = {}

    for bone in BODY_BONES:
        if bone not in mapping:
            print(f"{bone:<20} MISSING")
            continue

        idx = mapping[bone]
        node = nodes[idx]

        world = get_world_transform(
            idx, nodes, parents, cache
        )

        position = world[:3, 3]

        positions[bone] = position

        parent_idx = parents.get(idx)
        parent_name = (
            nodes[parent_idx].get("name", "")
            if parent_idx is not None
            else "ROOT"
        )

        print(f"\n{bone}")
        print("  Node:", node.get("name"))
        print("  Parent:", parent_name)
        print(
            "  World position:",
            np.round(position, 4)
        )
        print(
            "  Local rotation:",
            node.get("rotation", [0, 0, 0, 1])
        )

    print("\nREST BONE LENGTHS")
    print("-" * 65)

    pairs = [
        ("Left upper arm", "leftUpperArm", "leftLowerArm"),
        ("Left forearm", "leftLowerArm", "leftHand"),
        ("Right upper arm", "rightUpperArm", "rightLowerArm"),
        ("Right forearm", "rightLowerArm", "rightHand"),
    ]

    for label, start, end in pairs:
        if start not in positions or end not in positions:
            continue

        length = np.linalg.norm(
            positions[end] - positions[start]
        )

        print(f"{label:<20} {length:.4f} model units")

    output_dir = Path("data/reports/avatar")
    output_dir.mkdir(parents=True, exist_ok=True)

    output = output_dir / "vrm_rest_pose_report.json"

    report = {
        "file": str(path),
        "bones": {
            name: {
                "world_position": pos.tolist(),
                "node": mapping[name]
            }
            for name, pos in positions.items()
        }
    }

    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nSaved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)

    args = parser.parse_args()
    main(Path(args.input))
