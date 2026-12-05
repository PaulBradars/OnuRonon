from pathlib import Path
import argparse
import csv
import numpy as np


def longest_false_run(valid_array):
    max_run = 0
    current_run = 0

    for valid in valid_array:
        if not valid:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0

    return max_run


def calculate_max_jump(array, valid_mask):
    xyz = array[:, :, :3]

    max_jump = 0.0

    for i in range(1, len(xyz)):

        if not valid_mask[i]:
            continue

        if not valid_mask[i - 1]:
            continue

        previous = xyz[i - 1]
        current = xyz[i]

        if np.isnan(previous).any():
            continue

        if np.isnan(current).any():
            continue

        distances = np.linalg.norm(
            current - previous,
            axis=1
        )

        frame_max = float(
            np.max(distances)
        )

        max_jump = max(
            max_jump,
            frame_max
        )

    return max_jump


def analyze_file(npz_path):
    data = np.load(npz_path)

    frames = len(
        data["timestamps_ms"]
    )

    pose_valid = data["pose_valid"]
    left_valid = data["left_hand_valid"]
    right_valid = data["right_hand_valid"]

    pose_rate = float(
        pose_valid.mean()
    )

    left_rate = float(
        left_valid.mean()
    )

    right_rate = float(
        right_valid.mean()
    )

    pose_missing = int(
        np.sum(~pose_valid)
    )

    left_missing = int(
        np.sum(~left_valid)
    )

    right_missing = int(
        np.sum(~right_valid)
    )

    left_gap = longest_false_run(
        left_valid
    )

    right_gap = longest_false_run(
        right_valid
    )

    pose_jump = calculate_max_jump(
        data["pose_normalized"],
        pose_valid
    )

    left_jump = calculate_max_jump(
        data["left_hand_normalized"],
        left_valid
    )

    right_jump = calculate_max_jump(
        data["right_hand_normalized"],
        right_valid
    )

    problems = []

    # First-pass QC thresholds.
    # These are diagnostic, not final scientific thresholds.

    if pose_rate < 0.95:
        problems.append(
            "low_pose_detection"
        )

    if left_rate < 0.90:
        problems.append(
            "low_left_detection"
        )

    if right_rate < 0.90:
        problems.append(
            "low_right_detection"
        )

    if left_gap > 5:
        problems.append(
            "long_left_gap"
        )

    if right_gap > 5:
        problems.append(
            "long_right_gap"
        )

    if pose_jump > 0.30:
        problems.append(
            "possible_pose_jump"
        )

    if left_jump > 0.30:
        problems.append(
            "possible_left_jump"
        )

    if right_jump > 0.30:
        problems.append(
            "possible_right_jump"
        )

    if len(problems) == 0:
        status = "PASS"

    elif len(problems) <= 2:
        status = "REVIEW"

    else:
        status = "FAIL"

    return {
        "video": npz_path.name,
        "frames": frames,

        "pose_detection_percent":
            round(pose_rate * 100, 2),

        "left_detection_percent":
            round(left_rate * 100, 2),

        "right_detection_percent":
            round(right_rate * 100, 2),

        "pose_missing": pose_missing,
        "left_missing": left_missing,
        "right_missing": right_missing,

        "left_longest_gap": left_gap,
        "right_longest_gap": right_gap,

        "max_pose_jump":
            round(pose_jump, 4),

        "max_left_jump":
            round(left_jump, 4),

        "max_right_jump":
            round(right_jump, 4),

        "problems":
            ";".join(problems),

        "status": status
    }


def run_batch_qc(gloss):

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
        print(
            "No landmark files found."
        )
        return

    results = []

    print()
    print("==========================")
    print("Batch Landmark QC")
    print("==========================")
    print("Gloss:", gloss)
    print("Files:", len(files))
    print()

    for file in files:

        result = analyze_file(file)

        results.append(result)

        print(
            f"{file.name:<30} "
            f"Pose {result['pose_detection_percent']:>6.2f}% | "
            f"L {result['left_detection_percent']:>6.2f}% | "
            f"R {result['right_detection_percent']:>6.2f}% | "
            f"{result['status']}"
        )

    output_dir = Path(
        "data/reports/landmark_qc"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{gloss}_qc_summary.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("==========================")
    print("Summary")
    print("==========================")

    pass_count = sum(
        r["status"] == "PASS"
        for r in results
    )

    review_count = sum(
        r["status"] == "REVIEW"
        for r in results
    )

    fail_count = sum(
        r["status"] == "FAIL"
        for r in results
    )

    print("PASS:", pass_count)
    print("REVIEW:", review_count)
    print("FAIL:", fail_count)

    print()
    print(
        "Saved:",
        output_file
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gloss",
        required=True
    )

    args = parser.parse_args()

    run_batch_qc(
        args.gloss
    )