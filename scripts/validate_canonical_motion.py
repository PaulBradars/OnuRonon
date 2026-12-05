from pathlib import Path
import argparse
import numpy as np


BONES = {
    "shoulders": (11, 12),
    "left_upper_arm": (11, 13),
    "right_upper_arm": (12, 14),
    "left_forearm": (13, 15),
    "right_forearm": (14, 16),
}


def check_bone_lengths(pose):
    print("\nBONE LENGTH CONSISTENCY")
    print("-" * 45)

    for name, (a, b) in BONES.items():
        lengths = np.linalg.norm(
            pose[:, a, :] - pose[:, b, :],
            axis=1
        )

        lengths = lengths[np.isfinite(lengths)]

        if len(lengths) == 0:
            print(f"{name}: no valid frames")
            continue

        median = np.median(lengths)

        variation = (
            np.std(lengths) / median * 100
            if median > 1e-8 else np.nan
        )

        print(
            f"{name:<20}"
            f"median={median:.4f}  "
            f"CV={variation:.2f}%"
        )


def check_joint_jumps(pose, timestamps):
    print("\nBODY MOTION JUMPS")
    print("-" * 45)

    # Canonical position changes per adjacent frame.
    # These are diagnostic, not automatic failure criteria.
    for joint_name, joint_id in [
        ("left_elbow", 13),
        ("right_elbow", 14),
        ("left_wrist", 15),
        ("right_wrist", 16),
    ]:
        xyz = pose[:, joint_id, :]

        distances = np.linalg.norm(
            np.diff(xyz, axis=0),
            axis=1
        )

        finite = np.isfinite(distances)

        if not finite.any():
            continue

        frame_indices = np.where(finite)[0] + 1
        values = distances[finite]

        worst_index = np.argmax(values)
        worst_frame = frame_indices[worst_index]

        print(
            f"{joint_name:<15}"
            f"max displacement={values[worst_index]:.4f} "
            f"at frame {worst_frame}, "
            f"{timestamps[worst_frame]} ms"
        )


def check_palm_rotations(rotations, valid, name):
    print(f"\n{name.upper()} PALM ROTATION")
    print("-" * 45)

    orthogonality_errors = []
    angle_changes = []
    flip_frames = []

    identity = np.eye(3)

    for i in range(len(rotations)):
        if not valid[i]:
            continue

        R = rotations[i]

        if not np.isfinite(R).all():
            continue

        error = np.linalg.norm(
            R.T @ R - identity
        )
        orthogonality_errors.append(error)

        if i == 0 or not valid[i - 1]:
            continue

        R_previous = rotations[i - 1]

        if not np.isfinite(R_previous).all():
            continue

        relative = R_previous.T @ R

        cos_angle = (
            np.trace(relative) - 1
        ) / 2

        cos_angle = np.clip(cos_angle, -1, 1)

        angle = np.degrees(
            np.arccos(cos_angle)
        )

        angle_changes.append(angle)

        if angle > 90:
            flip_frames.append(i)

    if orthogonality_errors:
        print(
            "Max orthogonality error:",
            f"{max(orthogonality_errors):.6f}"
        )

    if angle_changes:
        print(
            "Median frame rotation:",
            f"{np.median(angle_changes):.2f} degrees"
        )
        print(
            "Maximum frame rotation:",
            f"{max(angle_changes):.2f} degrees"
        )

    print("Possible >90° flips:", flip_frames)


def main(path):
    data = np.load(path)

    pose = data["pose_body_canonical"]
    timestamps = data["timestamps_ms"]

    print("CANONICAL MOTION VALIDATION")
    print("=" * 45)

    print("Frames:", len(timestamps))
    print("Gloss:", str(data["gloss"]))

    check_bone_lengths(pose)
    check_joint_jumps(pose, timestamps)

    check_palm_rotations(
        data["left_palm_rotation"],
        data["left_hand_valid"],
        "left"
    )

    check_palm_rotations(
        data["right_palm_rotation"],
        data["right_hand_valid"],
        "right"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    main(Path(args.input))