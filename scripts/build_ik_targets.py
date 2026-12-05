
from pathlib import Path
import argparse
import numpy as np


ARMS = {
    "left": {
        "shoulder": 11,
        "elbow": 13,
        "wrist": 15,
    },
    "right": {
        "shoulder": 12,
        "elbow": 14,
        "wrist": 16,
    },
}

# Values measured from the VRM rest pose
AVATAR_UPPER_ARM = 0.2404
AVATAR_FOREARM = 0.2642


def normalize(vector):
    length = np.linalg.norm(vector)

    if not np.isfinite(length) or length < 1e-8:
        return None

    return vector / length


def build_arm_targets(pose, valid, indices):
    frames = len(pose)

    shoulder_id = indices["shoulder"]
    elbow_id = indices["elbow"]
    wrist_id = indices["wrist"]

    result = np.full(
        (frames, 3, 3),
        np.nan,
        dtype=np.float32
    )

    output_valid = np.zeros(
        frames,
        dtype=bool
    )

    for frame in range(frames):

        if not valid[frame]:
            continue

        shoulder = pose[frame, shoulder_id]
        elbow = pose[frame, elbow_id]
        wrist = pose[frame, wrist_id]

        if not np.isfinite(
            [shoulder, elbow, wrist]
        ).all():
            continue

        upper_direction = normalize(
            elbow - shoulder
        )

        lower_direction = normalize(
            wrist - elbow
        )

        if (
            upper_direction is None
            or lower_direction is None
        ):
            continue

        # Make avatar shoulder the local origin.
        avatar_shoulder = np.zeros(3)

        avatar_elbow = (
            avatar_shoulder
            + upper_direction * AVATAR_UPPER_ARM
        )

        avatar_wrist = (
            avatar_elbow
            + lower_direction * AVATAR_FOREARM
        )

        result[frame, 0] = avatar_shoulder
        result[frame, 1] = avatar_elbow
        result[frame, 2] = avatar_wrist

        output_valid[frame] = True

    return result, output_valid


def main(input_path):
    path = Path(input_path)

    with np.load(path) as data:
        pose = data["pose_body_canonical"]
        valid = data["pose_canonical_valid"]

        left_targets, left_valid = (
            build_arm_targets(
                pose,
                valid,
                ARMS["left"]
            )
        )

        right_targets, right_valid = (
            build_arm_targets(
                pose,
                valid,
                ARMS["right"]
            )
        )

        output_dir = Path(
            "data/processed/ik_targets"
        ) / str(data["gloss"])

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        video_name = path.stem.replace(
            "_canonical_motion", ""
        )

        output_path = (
            output_dir
            / f"{video_name}_ik_targets.npz"
        )

        np.savez_compressed(
            output_path,

            timestamps_ms=data["timestamps_ms"],

            left_arm_targets=left_targets,
            right_arm_targets=right_targets,

            left_valid=left_valid,
            right_valid=right_valid,

            avatar_upper_arm_length=np.float32(
                AVATAR_UPPER_ARM
            ),

            avatar_forearm_length=np.float32(
                AVATAR_FOREARM
            )
        )

        print("\nIK TARGET GENERATION")
        print("=" * 45)
        print("Frames:", len(pose))
        print(
            "Left valid:",
            np.sum(left_valid)
        )
        print(
            "Right valid:",
            np.sum(right_valid)
        )
        print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()
    main(args.input)
