from pathlib import Path
import argparse
import numpy as np


FRAME_KEYS = [
    "timestamps_ms",
    "pose_normalized",
    "pose_world",
    "left_hand_normalized",
    "left_hand_world",
    "right_hand_normalized",
    "right_hand_world",
    "pose_valid",
    "left_hand_valid",
    "right_hand_valid",
]


def trim_landmarks(input_path, start_frame, end_frame, output_path=None):
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    data = np.load(input_path)

    total_frames = len(data["timestamps_ms"])

    if start_frame < 0:
        raise ValueError("start_frame cannot be negative")

    if end_frame >= total_frames:
        raise ValueError(
            f"end_frame must be < {total_frames}"
        )

    if end_frame < start_frame:
        raise ValueError(
            "end_frame must be >= start_frame"
        )

    # Python slicing excludes the last index,
    # so use end_frame + 1
    start = start_frame
    end = end_frame + 1

    if output_path is None:
        output_dir = Path("data/processed/trimmed")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = (
            output_dir /
            f"{input_path.stem}_trimmed.npz"
        )
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    output = {}

    for key in data.files:

        if key in FRAME_KEYS:
            output[key] = data[key][start:end]
        else:
            output[key] = data[key]

    # Make timestamps begin at 0 again
    timestamps = output["timestamps_ms"]

    if len(timestamps) > 0:
        output["timestamps_ms"] = (
            timestamps - timestamps[0]
        )

    output["original_start_frame"] = np.int32(start_frame)
    output["original_end_frame"] = np.int32(end_frame)

    np.savez_compressed(
        output_path,
        **output
    )

    print()
    print("Trim complete")
    print("-------------")
    print("Original frames:", total_frames)
    print(
        "Selected frames:",
        start_frame,
        "to",
        end_frame
    )
    print(
        "Trimmed frames:",
        end_frame - start_frame + 1
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--start",
        type=int,
        required=True
    )

    parser.add_argument(
        "--end",
        type=int,
        required=True
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    trim_landmarks(
        args.input,
        args.start,
        args.end,
        args.output
    )