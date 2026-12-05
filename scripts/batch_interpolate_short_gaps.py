from pathlib import Path
import argparse
import numpy as np

from interpolate_short_gaps import process_file


def batch_process(gloss, max_gap=2):

    input_dir = (
        Path("data/landmarks")
        / gloss
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            input_dir
        )

    files = sorted(
        input_dir.glob(
            "*_landmarks.npz"
        )
    )

    if not files:
        print("No landmark files found.")
        return

    output_dir = (
        Path("data/cleaned_motion")
        / gloss
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print()
    print("==============================")
    print("Batch Short-Gap Interpolation")
    print("==============================")
    print("Gloss:", gloss)
    print("Files:", len(files))
    print("Maximum gap:", max_gap)
    print()

    total_pose_interpolated = 0
    total_left_interpolated = 0
    total_right_interpolated = 0

    total_pose_remaining = 0
    total_left_remaining = 0
    total_right_remaining = 0

    for index, input_file in enumerate(
        files,
        start=1
    ):

        video_name = (
            input_file.stem
            .replace(
                "_landmarks",
                ""
            )
        )

        output_file = (
            output_dir
            / f"{video_name}_cleaned.npz"
        )

        print()
        print(
            f"[{index}/{len(files)}] "
            f"{input_file.name}"
        )

        process_file(
            input_file,
            output_file,
            max_gap
        )

        # Read cleaned result for summary
        data = np.load(
            output_file
        )

        pose_interpolated = int(
            np.sum(
                data[
                    "pose_interpolated"
                ]
            )
        )

        left_interpolated = int(
            np.sum(
                data[
                    "left_hand_interpolated"
                ]
            )
        )

        right_interpolated = int(
            np.sum(
                data[
                    "right_hand_interpolated"
                ]
            )
        )

        pose_remaining = int(
            np.sum(
                ~data["pose_usable"]
            )
        )

        left_remaining = int(
            np.sum(
                ~data[
                    "left_hand_usable"
                ]
            )
        )

        right_remaining = int(
            np.sum(
                ~data[
                    "right_hand_usable"
                ]
            )
        )

        total_pose_interpolated += (
            pose_interpolated
        )

        total_left_interpolated += (
            left_interpolated
        )

        total_right_interpolated += (
            right_interpolated
        )

        total_pose_remaining += (
            pose_remaining
        )

        total_left_remaining += (
            left_remaining
        )

        total_right_remaining += (
            right_remaining
        )

    print()
    print("==============================")
    print("Batch Summary")
    print("==============================")

    print(
        "Pose interpolated:",
        total_pose_interpolated
    )

    print(
        "Left hand interpolated:",
        total_left_interpolated
    )

    print(
        "Right hand interpolated:",
        total_right_interpolated
    )

    print()

    print(
        "Pose remaining unusable:",
        total_pose_remaining
    )

    print(
        "Left remaining unusable:",
        total_left_remaining
    )

    print(
        "Right remaining unusable:",
        total_right_remaining
    )

    print()
    print(
        "Cleaned data saved under:",
        output_dir
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gloss",
        required=True
    )

    parser.add_argument(
        "--max-gap",
        type=int,
        default=2
    )

    args = parser.parse_args()

    batch_process(
        args.gloss,
        args.max_gap
    )