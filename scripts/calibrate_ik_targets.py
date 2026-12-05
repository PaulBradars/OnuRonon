
from pathlib import Path
import argparse
import numpy as np


# VRM rest-pose upper-arm root positions,
# obtained from inspect_vrm_rest_pose.py
AVATAR_LEFT_SHOULDER = np.array(
    [0.1338, 1.4044, -0.0299],
    dtype=np.float32
)

AVATAR_RIGHT_SHOULDER = np.array(
    [-0.1338, 1.4044, -0.0299],
    dtype=np.float32
)


# Candidate coordinate transformation:
# 180 degree rotation around Y
SOURCE_TO_AVATAR = np.array([
    [-1.0, 0.0,  0.0],
    [ 0.0, 1.0,  0.0],
    [ 0.0, 0.0, -1.0]
], dtype=np.float32)


def transform_arm(arm_targets, shoulder_position):
    """
    Convert shoulder-relative arm positions
    from canonical-body directions to
    avatar-world candidate positions.
    """

    # arm_targets shape: (T, 3, 3)
    # joints: shoulder, elbow, wrist

    # Row-vector convention
    rotated = arm_targets @ SOURCE_TO_AVATAR.T

    # Place arm at the avatar's
    # actual upper-arm root position.
    return rotated + shoulder_position


def calculate_lengths(arms):
    upper_lengths = np.linalg.norm(
        arms[:, 1] - arms[:, 0],
        axis=1
    )

    forearm_lengths = np.linalg.norm(
        arms[:, 2] - arms[:, 1],
        axis=1
    )

    return upper_lengths, forearm_lengths


def main(input_path):
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    data = np.load(input_path)

    left = transform_arm(
        data["left_arm_targets"],
        AVATAR_LEFT_SHOULDER
    )

    right = transform_arm(
        data["right_arm_targets"],
        AVATAR_RIGHT_SHOULDER
    )

    # Verify transformation is a proper rotation
    determinant = np.linalg.det(
        SOURCE_TO_AVATAR
    )

    print()
    print("=" * 50)
    print("IK COORDINATE CALIBRATION")
    print("=" * 50)

    print("Frames:", len(left))
    print("Transformation determinant:", determinant)

    for name, arm in [
        ("LEFT", left),
        ("RIGHT", right)
    ]:
        upper, forearm = calculate_lengths(arm)

        print()
        print(name, "ARM")
        print("-" * 30)

        valid_upper = upper[np.isfinite(upper)]
        valid_forearm = forearm[np.isfinite(forearm)]

        if len(valid_upper):
            print(
                "Median upper arm:",
                round(float(np.median(valid_upper)), 4)
            )

        if len(valid_forearm):
            print(
                "Median forearm:",
                round(float(np.median(valid_forearm)), 4)
            )

        print(
            "First frame shoulder:",
            np.round(arm[0, 0], 4)
        )

        print(
            "First frame elbow:",
            np.round(arm[0, 1], 4)
        )

        print(
            "First frame wrist:",
            np.round(arm[0, 2], 4)
        )

    output_dir = (
        Path("data/processed/calibrated_ik")
        / "LOVE"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir /
        "video01_calibrated_ik.npz"
    )

    np.savez_compressed(
        output_path,

        timestamps_ms=data["timestamps_ms"],

        left_arm_world=left,
        right_arm_world=right,

        left_valid=data["left_valid"],
        right_valid=data["right_valid"],

        source_to_avatar_rotation=
            SOURCE_TO_AVATAR,

        coordinate_mapping_status=np.array(
            "candidate_unverified"
        )
    )

    print()
    print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    main(args.input)
