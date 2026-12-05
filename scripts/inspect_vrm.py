
from pathlib import Path
import argparse
import json
import struct


HUMANOID_BONES = [
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",

    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",

    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
]

FINGER_NAMES = [
    "Thumb",
    "Index",
    "Middle",
    "Ring",
    "Little",
]


def read_vrm(path):
    """Extract the JSON chunk from a GLB/VRM file."""

    with open(path, "rb") as f:
        header = f.read(12)

        if len(header) != 12:
            raise ValueError("File is too short.")

        magic, version, length = struct.unpack(
            "<4sII", header
        )

        if magic != b"glTF":
            raise ValueError(
                "Not a valid binary glTF/VRM file."
            )

        if version != 2:
            raise ValueError(
                f"Unsupported GLB version: {version}"
            )

        chunk_header = f.read(8)

        chunk_length, chunk_type = struct.unpack(
            "<I4s", chunk_header
        )

        if chunk_type != b"JSON":
            raise ValueError(
                "First GLB chunk is not JSON."
            )

        json_bytes = f.read(chunk_length)

    return json.loads(
        json_bytes.decode("utf-8")
    )


def get_humanoid_bones(gltf):
    """Support both VRM 0.x and VRM 1.0."""

    extensions = gltf.get("extensions", {})

    if "VRMC_vrm" in extensions:
        version = "VRM 1.0"

        humanoid = (
            extensions["VRMC_vrm"]
            .get("humanoid", {})
        )

        bones = humanoid.get("humanBones", {})

        mapping = {
            name: info["node"]
            for name, info in bones.items()
            if "node" in info
        }

        return version, mapping

    if "VRM" in extensions:
        version = "VRM 0.x"

        humanoid = (
            extensions["VRM"]
            .get("humanoid", {})
        )

        bones = humanoid.get("humanBones", [])

        mapping = {
            item["bone"]: item["node"]
            for item in bones
            if "bone" in item and "node" in item
        }

        return version, mapping

    return "Unknown / generic GLB", {}


def inspect(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    gltf = read_vrm(path)

    nodes = gltf.get("nodes", [])

    version, bone_mapping = get_humanoid_bones(
        gltf
    )

    print()
    print("=" * 50)
    print("VRM AVATAR INSPECTION")
    print("=" * 50)

    print("File:", path)
    print("Format:", version)
    print("Nodes:", len(nodes))
    print("Skins:", len(gltf.get("skins", [])))

    print()
    print("HUMANOID BODY BONES")
    print("-" * 50)

    for bone in HUMANOID_BONES:
        node_id = bone_mapping.get(bone)

        if node_id is None:
            print(f"{bone:<22} MISSING")
            continue

        node_name = nodes[node_id].get(
            "name", f"Node_{node_id}"
        )

        print(
            f"{bone:<22} "
            f"node={node_id:<4} "
            f"{node_name}"
        )

    print()
    print("FINGER BONES")
    print("-" * 50)

    for side in ["left", "right"]:
        print()
        print(side.upper(), "HAND")

        for finger in FINGER_NAMES:
            found = []

            for part in [
                "Metacarpal",
                "Proximal",
                "Intermediate",
                "Distal",
            ]:
                bone_name = (
                    side + finger + part
                )

                if bone_name in bone_mapping:
                    found.append(bone_name)

            # VRM 0.x can use thumb bone names
            # such as thumbProximal etc.
            for part in [
                "Proximal",
                "Intermediate",
                "Distal",
            ]:
                bone_name = (
                    side + finger + part
                )

                if (
                    bone_name in bone_mapping
                    and bone_name not in found
                ):
                    found.append(bone_name)

            if found:
                print(
                    f"  {finger:<8} "
                    f"{len(found)} bones: "
                    + ", ".join(found)
                )
            else:
                print(
                    f"  {finger:<8} "
                    "NOT MAPPED"
                )

    print()
    print("SKIN JOINT COUNTS")
    print("-" * 50)

    for i, skin in enumerate(
        gltf.get("skins", [])
    ):
        print(
            f"Skin {i}: "
            f"{len(skin.get('joints', []))} joints"
        )

    print()
    print("Saving rig report...")

    output_dir = Path("data/reports/avatar")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output = output_dir / "vrm_rig_report.json"

    report = {
        "file": str(path),
        "version": version,
        "total_nodes": len(nodes),
        "total_skins": len(
            gltf.get("skins", [])
        ),
        "humanoid_bones": {
            name: {
                "node_id": node_id,
                "node_name": nodes[node_id].get(
                    "name", ""
                )
            }
            for name, node_id
            in bone_mapping.items()
        },
    }

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            indent=4
        )

    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    inspect(args.input)
