from pathlib import Path
import argparse
import numpy as np


JUMP_THRESHOLD = 0.30


def find_missing_runs(valid):
    runs = []

    start = None

    for i, value in enumerate(valid):

        if not value and start is None:
            start = i

        elif value and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append(
            (start, len(valid) - 1)
        )

    return runs


def find_jump_frames(array, valid):
    xyz = array[:, :, :3]

    results = []

    for frame in range(1, len(xyz)):

        if not (
            valid[frame]
            and valid[frame - 1]
        ):
            continue

        previous = xyz[frame - 1]
        current = xyz[frame]

        if (
            np.isnan(previous).any()
            or np.isnan(current).any()
        ):
            continue

        distances = np.linalg.norm(
            current - previous,
            axis=1
        )

        max_jump = float(
            np.max(distances)
        )

        landmark_index = int(
            np.argmax(distances)
        )

        if max_jump > JUMP_THRESHOLD:

            results.append({
                "frame": frame,
                "landmark": landmark_index,
                "jump": max_jump
            })

    return results


def print_runs(name, runs, timestamps):

    print()
    print(name)

    if not runs:
        print("  None")
        return

    for start, end in runs:

        start_ms = timestamps[start]
        end_ms = timestamps[end]

        length = end - start + 1

        print(
            f"  frames {start}-{end} "
            f"({length} frames) "
            f"| {start_ms}-{end_ms} ms"
        )


def print_jumps(name, jumps, timestamps):

    print()
    print(name)

    if not jumps:
        print("  None")
        return

    for item in jumps:

        frame = item["frame"]

        print(
            f"  frame {frame} "
            f"| {timestamps[frame]} ms "
            f"| landmark {item['landmark']} "
            f"| jump={item['jump']:.4f}"
        )


def analyze(npz_path):

    npz_path = Path(npz_path)

    if not npz_path.exists():
        raise FileNotFoundError(
            npz_path
        )

    data = np.load(npz_path)

    timestamps = data["timestamps_ms"]

    print()
    print("==============================")
    print("QC Problem Localization")
    print("==============================")
    print("File:", npz_path.name)
    print("Frames:", len(timestamps))

    pose_missing = find_missing_runs(
        data["pose_valid"]
    )

    left_missing = find_missing_runs(
        data["left_hand_valid"]
    )

    right_missing = find_missing_runs(
        data["right_hand_valid"]
    )

    pose_jumps = find_jump_frames(
        data["pose_normalized"],
        data["pose_valid"]
    )

    left_jumps = find_jump_frames(
        data["left_hand_normalized"],
        data["left_hand_valid"]
    )

    right_jumps = find_jump_frames(
        data["right_hand_normalized"],
        data["right_hand_valid"]
    )

    print_runs(
        "POSE MISSING",
        pose_missing,
        timestamps
    )

    print_runs(
        "LEFT HAND MISSING",
        left_missing,
        timestamps
    )

    print_runs(
        "RIGHT HAND MISSING",
        right_missing,
        timestamps
    )

    print_jumps(
        "POSE JUMPS",
        pose_jumps,
        timestamps
    )

    print_jumps(
        "LEFT HAND JUMPS",
        left_jumps,
        timestamps
    )

    print_jumps(
        "RIGHT HAND JUMPS",
        right_jumps,
        timestamps
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    analyze(
        args.input
    )