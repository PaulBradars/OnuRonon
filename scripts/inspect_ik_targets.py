
from pathlib import Path
import argparse
import numpy as np


ARMS = {
    "left": (11, 13, 15),
    "right": (12, 14, 16)
}

# From the inspected VRM rest pose
AVATAR_UPPER_ARM = 0.2404
AVATAR_FOREARM = 0.2642


def calculate_elbow_angle(shoulder, elbow, wrist):
    upper = shoulder - elbow
    lower = wrist - elbow

    upper_len = np.linalg.norm(upper)
    lower_len = np.linalg.norm(lower)

    if upper_len < 1e-8 or lower_len < 1e-8:
        return np.nan

    cosine = np.dot(upper, lower) / (
        upper_len * lower_len
    )

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def inspect_arm(pose, valid, side, indices):
    shoulder_id, elbow_id, wrist_id = indices

    angles = []
    reaches = []

    for frame in range(len(pose)):
        if not valid[frame]:
            continue

        shoulder = pose[frame, shoulder_id]
        elbow = pose[frame, elbow_id]
        wrist = pose[frame, wrist_id]

        if not np.isfinite(
            np.stack([shoulder, elbow, wrist])
        ).all():
            continue

        angle = calculate_elbow_angle(
            shoulder, elbow, wrist
        )

        reach = np.linalg.norm(
            wrist - shoulder
        )

        if np.isfinite(angle):
            angles.append(angle)
            reaches.append(reach)

    angles = np.asarray(angles)
    reaches = np.asarray(reaches)

    print(f"\n{side.upper()} ARM")
    print("-" * 45)

    if len(angles) == 0:
        print("No valid measurements.")
        return

    print("Frames analyzed:", len(angles))

    print(
        "Median elbow angle:",
        round(float(np.median(angles)), 2),
        "degrees"
    )

    print(
        "Minimum elbow angle:",
        round(float(np.min(angles)), 2)
    )

    print(
        "Maximum elbow angle:",
        round(float(np.max(angles)), 2)
    )

    print(
        "Median shoulder-wrist distance:",
        round(float(np.median(reaches)), 4),
        "canonical units"
    )

    print(
        "Maximum shoulder-wrist distance:",
        round(float(np.max(reaches)), 4),
        "canonical units"
    )


def main(input_path):
    path = Path(input_path)

    with np.load(path) as data:
        pose = data["pose_body_canonical"]
        valid = data["pose_canonical_valid"]

        print("\nIK TARGET INSPECTION")
        print("=" * 45)
        print("File:", path)
        print("Frames:", len(pose))

        print("\nAvatar arm geometry")
        print(
            "Upper arm:",
            AVATAR_UPPER_ARM
        )
        print(
            "Forearm:",
            AVATAR_FOREARM
        )
        print(
            "Maximum arm reach:",
            round(
                AVATAR_UPPER_ARM + AVATAR_FOREARM,
                4
            )
        )

        for side, indices in ARMS.items():
            inspect_arm(
                pose,
                valid,
                side,
                indices
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    main(args.input)
