
from pathlib import Path
import argparse
import numpy as np

from scipy.spatial.transform import Rotation

from inspect_vrm_rest_pose import (
    load_gltf,
    get_world_transform,
    local_transform,
)


ARMS = {
    "left": (
        "leftUpperArm",
        "leftLowerArm",
        "leftHand",
    ),
    "right": (
        "rightUpperArm",
        "rightLowerArm",
        "rightHand",
    ),
}


def unit(v):
    n = np.linalg.norm(v)

    if not np.isfinite(n) or n < 1e-8:
        raise ValueError("Invalid direction vector")

    return v / n


def pure_rotation(matrix):
    """
    Remove small numerical scaling/shearing
    from a 3x3 transform using SVD.
    """

    u, _, vt = np.linalg.svd(matrix[:3, :3])

    r = u @ vt

    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt

    return r


def rotation_between(a, b):
    """
    Minimum rotation mapping direction a to b.

    Returns a scipy Rotation object.
    """

    a = unit(a)
    b = unit(b)

    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1, 1))

    cross_length = np.linalg.norm(cross)

    if cross_length < 1e-8:

        if dot > 0:
            return Rotation.identity()

        # 180-degree rotation around any axis
        # perpendicular to a.
        reference = np.array([1.0, 0.0, 0.0])

        if abs(np.dot(a, reference)) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])

        axis = unit(np.cross(a, reference))

        return Rotation.from_rotvec(
            np.pi * axis
        )

    axis = cross / cross_length

    angle = np.arctan2(cross_length, dot)

    return Rotation.from_rotvec(
        angle * axis
    )


def inspect_avatar(avatar_path):
    gltf = load_gltf(avatar_path)

    nodes = gltf["nodes"]

    human_bones = (
        gltf["extensions"]["VRMC_vrm"]
        ["humanoid"]["humanBones"]
    )

    mapping = {
        name: value["node"]
        for name, value in human_bones.items()
        if "node" in value
    }

    parents = {}

    for parent_id, node in enumerate(nodes):
        for child_id in node.get("children", []):
            parents[child_id] = parent_id

    cache = {}

    def world(node_id):
        return get_world_transform(
            node_id, nodes, parents, cache
        )

    results = {}

    for side, names in ARMS.items():

        upper_name, lower_name, hand_name = names

        upper_id = mapping[upper_name]
        lower_id = mapping[lower_name]
        hand_id = mapping[hand_name]

        upper_parent_id = parents[upper_id]

        upper_world = world(upper_id)
        lower_world = world(lower_id)
        hand_world = world(hand_id)

        upper_pos = upper_world[:3, 3]
        lower_pos = lower_world[:3, 3]
        hand_pos = hand_world[:3, 3]

        upper_vector = lower_pos - upper_pos
        forearm_vector = hand_pos - lower_pos

        results[side] = {
            "upper_node": upper_id,
            "lower_node": lower_id,

            "upper_world_rotation":
                pure_rotation(upper_world),

            "upper_parent_rotation":
                pure_rotation(world(upper_parent_id)),

            "lower_local_rotation":
                pure_rotation(
                    local_transform(nodes[lower_id])
                ),

            "rest_upper_direction":
                unit(upper_vector),

            "rest_forearm_direction":
                unit(forearm_vector),

            "upper_length":
                np.linalg.norm(upper_vector),

            "forearm_length":
                np.linalg.norm(forearm_vector),

            "rest_upper_position": upper_pos,
        }

    return results


def generate_arm_rotations(
    targets,
    valid,
    rig,
):
    """
    Produce absolute LOCAL quaternions for
    upper-arm and lower-arm VRM nodes.

    The shoulder parent remains in its rest pose.
    """

    frames = len(targets)

    upper_quats = np.full(
        (frames, 4), np.nan, dtype=np.float32
    )

    lower_quats = np.full(
        (frames, 4), np.nan, dtype=np.float32
    )

    upper_world_rest = rig["upper_world_rotation"]
    parent_world_rest = rig["upper_parent_rotation"]
    lower_local_rest = rig["lower_local_rotation"]

    source_upper = rig["rest_upper_direction"]
    source_forearm = rig["rest_forearm_direction"]

    upper_errors = []
    forearm_errors = []

    for frame in range(frames):

        if not valid[frame]:
            continue

        shoulder, elbow, wrist = targets[frame]

        if not np.isfinite(targets[frame]).all():
            continue

        try:
            desired_upper = unit(elbow - shoulder)
            desired_forearm = unit(wrist - elbow)

            # --------------------------------
            # Upper arm: rest direction -> target
            # --------------------------------

            upper_delta = rotation_between(
                source_upper,
                desired_upper
            ).as_matrix()

            upper_world_target = (
                upper_delta @ upper_world_rest
            )

            upper_local_target = (
                parent_world_rest.T
                @ upper_world_target
            )

            # --------------------------------
            # Forearm: inherit upper-arm rotation
            # --------------------------------

            # Where the forearm points if only
            # the upper arm has been animated.
            current_forearm_direction = (
                upper_world_target
                @ upper_world_rest.T
                @ source_forearm
            )

            forearm_delta = rotation_between(
                current_forearm_direction,
                desired_forearm
            ).as_matrix()

            lower_world_before_delta = (
                upper_world_target
                @ lower_local_rest
            )

            lower_world_target = (
                forearm_delta
                @ lower_world_before_delta
            )

            lower_local_target = (
                upper_world_target.T
                @ lower_world_target
            )

            upper_quats[frame] = (
                Rotation.from_matrix(
                    upper_local_target
                ).as_quat()
            )

            lower_quats[frame] = (
                Rotation.from_matrix(
                    lower_local_target
                ).as_quat()
            )

            # --------------------------------
            # Forward-kinematics verification
            # --------------------------------

            fk_elbow = (
                shoulder
                + upper_world_target
                @ upper_world_rest.T
                @ source_upper
                * rig["upper_length"]
            )

            fk_wrist = (
                fk_elbow
                + lower_world_target
                @ (
                    upper_world_rest
                    @ lower_local_rest
                ).T
                @ source_forearm
                * rig["forearm_length"]
            )

            upper_errors.append(
                np.linalg.norm(fk_elbow - elbow)
            )

            forearm_errors.append(
                np.linalg.norm(fk_wrist - wrist)
            )

        except ValueError:
            continue

    # Normalize valid quaternion tracks.
    for quats in (upper_quats, lower_quats):

        valid_quats = np.isfinite(quats).all(axis=1)

        norms = np.linalg.norm(
            quats[valid_quats],
            axis=1,
            keepdims=True
        )

        quats[valid_quats] /= norms

        # Keep quaternion signs temporally
        # consistent (q and -q mean the same
        # rotation, but can affect interpolation).
        previous = None

        for index in np.where(valid_quats)[0]:

            if previous is not None:
                if np.dot(
                    quats[index],
                    quats[previous]
                ) < 0:
                    quats[index] *= -1

            previous = index

    return {
        "upper": upper_quats,
        "lower": lower_quats,
        "upper_error": np.asarray(upper_errors),
        "wrist_error": np.asarray(forearm_errors),
    }


def main(avatar_path, targets_path):

    rig_data = inspect_avatar(avatar_path)

    with np.load(targets_path) as data:

        timestamps = data["timestamps_ms"].copy()

        result = {}

        for side in ("left", "right"):

            arm_targets = data[
                f"{side}_arm_world"
            ]

            valid = data[
                f"{side}_valid"
            ]

            calculated = generate_arm_rotations(
                arm_targets,
                valid,
                rig_data[side],
            )

            result[f"{side}_upper_arm_local_quat"] = (
                calculated["upper"]
            )

            result[f"{side}_lower_arm_local_quat"] = (
                calculated["lower"]
            )

            print(f"\n{side.upper()} ARM")

            valid_count = int(
                np.isfinite(
                    calculated["upper"]
                ).all(axis=1).sum()
            )

            print("Frames:", len(timestamps))
            print("Rotation frames:", valid_count)

            for label, key in [
                ("Elbow error", "upper_error"),
                ("Wrist error", "wrist_error"),
            ]:

                errors = calculated[key]

                if len(errors):
                    print(
                        f"{label}: "
                        f"mean={np.mean(errors):.6f}, "
                        f"max={np.max(errors):.6f}"
                    )

    output_dir = Path(
        "data/processed/vrm_rotations/LOVE"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / "video01_arm_rotations.npz"
    )

    np.savez_compressed(
        output_file,
        timestamps_ms=timestamps,
        **result,
        status=np.array(
            "candidate_requires_visual_validation"
        ),
        quaternion_order=np.array("xyzw"),
    )

    print("\nSaved:", output_file)
    print(
        "NOTE: These are candidate RAW bone-local "
        "quaternions, not normalized VRM rotations."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--avatar",
        required=True
    )

    parser.add_argument(
        "--targets",
        required=True
    )

    args = parser.parse_args()

    main(
        args.avatar,
        args.targets
    )
