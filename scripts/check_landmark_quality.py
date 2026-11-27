from pathlib import Path
import argparse
import json
import numpy as np


def longest_false_run(valid_array):
    """
    Finds the longest consecutive sequence
    where detection was missing.
    """
    max_run = 0
    current_run = 0

    for valid in valid_array:
        if not valid:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0

    return max_run


def calculate_motion_jumps(array, valid_mask):
    """
    Measures sudden frame-to-frame landmark jumps.

    Uses normalized XYZ coordinates.
    """

    xyz = array[:, :, :3]

    jumps = []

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

        distance = np.linalg.norm(
            current - previous,
            axis=1
        )

        jumps.append(
            float(np.max(distance))
        )

    return jumps


def check_quality(npz_path):

    npz_path = Path(npz_path)

    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    data = np.load(npz_path)

    frames = len(data["timestamps_ms"])

    pose_valid = data["pose_valid"]
    left_valid = data["left_hand_valid"]
    right_valid = data["right_hand_valid"]

    pose_rate = float(pose_valid.mean())
    left_rate = float(left_valid.mean())
    right_rate = float(right_valid.mean())

    pose_missing = int(
        np.sum(~pose_valid)
    )

    left_missing = int(
        np.sum(~left_valid)
    )

    right_missing = int(
        np.sum(~right_valid)
    )

    left_longest_gap = longest_false_run(
        left_valid
    )

    right_longest_gap = longest_false_run(
        right_valid
    )

    left_jumps = calculate_motion_jumps(
        data["left_hand_normalized"],
        left_valid
    )

    right_jumps = calculate_motion_jumps(
        data["right_hand_normalized"],
        right_valid
    )

    pose_jumps = calculate_motion_jumps(
        data["pose_normalized"],
        pose_valid
    )

    max_left_jump = (
        max(left_jumps)
        if left_jumps
        else 0
    )

    max_right_jump = (
        max(right_jumps)
        if right_jumps
        else 0
    )

    max_pose_jump = (
        max(pose_jumps)
        if pose_jumps
        else 0
    )

    # -------------------------
    # Simple first-pass rules
    # -------------------------

    problems = []

    if pose_rate < 0.95:
        problems.append(
            "low_pose_detection"
        )

    if left_rate < 0.90:
        problems.append(
            "low_left_hand_detection"
        )

    if right_rate < 0.90:
        problems.append(
            "low_right_hand_detection"
        )

    if left_longest_gap > 5:
        problems.append(
            "long_left_hand_gap"
        )

    if right_longest_gap > 5:
        problems.append(
            "long_right_hand_gap"
        )

    # These jump thresholds are only
    # initial diagnostic values.
    if max_left_jump > 0.30:
        problems.append(
            "possible_left_hand_jump"
        )

    if max_right_jump > 0.30:
        problems.append(
            "possible_right_hand_jump"
        )

    if max_pose_jump > 0.30:
        problems.append(
            "possible_pose_jump"
        )

    if len(problems) == 0:
        status = "PASS"

    elif len(problems) <= 2:
        status = "REVIEW"

    else:
        status = "FAIL"

    report = {

        "file": str(npz_path),

        "frames": frames,

        "pose_detection_rate": pose_rate,
        "left_hand_detection_rate": left_rate,
        "right_hand_detection_rate": right_rate,

        "pose_missing_frames": pose_missing,
        "left_missing_frames": left_missing,
        "right_missing_frames": right_missing,

        "left_longest_missing_gap":
            left_longest_gap,

        "right_longest_missing_gap":
            right_longest_gap,

        "max_pose_jump":
            max_pose_jump,

        "max_left_hand_jump":
            max_left_jump,

        "max_right_hand_jump":
            max_right_jump,

        "problems": problems,

        "status": status
    }

    print()
    print("Landmark QC")
    print("===========")

    print("Frames:", frames)

    print(
        f"Pose detection: "
        f"{pose_rate * 100:.1f}%"
    )

    print(
        f"Left hand detection: "
        f"{left_rate * 100:.1f}%"
    )

    print(
        f"Right hand detection: "
        f"{right_rate * 100:.1f}%"
    )

    print()
    print(
        "Longest left-hand gap:",
        left_longest_gap
    )

    print(
        "Longest right-hand gap:",
        right_longest_gap
    )

    print()
    print(
        "Maximum pose jump:",
        round(max_pose_jump, 4)
    )

    print(
        "Maximum left-hand jump:",
        round(max_left_jump, 4)
    )

    print(
        "Maximum right-hand jump:",
        round(max_right_jump, 4)
    )

    print()
    print("Problems:", problems)
    print("STATUS:", status)

    report_dir = Path(
        "data/reports/landmark_qc"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        report_dir /
        f"{npz_path.stem}_qc.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    print()
    print(
        "Report saved:",
        output_file
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    check_quality(
        args.input
    )