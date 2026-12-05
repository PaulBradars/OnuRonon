from pathlib import Path
import argparse
import csv
import numpy as np


POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
HAND_WRIST = 0


def distance_2d(a, b):
    return float(
        np.linalg.norm(
            a[:2] - b[:2]
        )
    )


def consecutive_runs(frames):
    if not frames:
        return []

    runs = []
    start = frames[0]
    previous = frames[0]

    for frame in frames[1:]:

        if frame == previous + 1:
            previous = frame
            continue

        runs.append(
            (start, previous)
        )

        start = frame
        previous = frame

    runs.append(
        (start, previous)
    )

    return runs


def analyze_file(npz_path, margin=0.03):

    data = np.load(npz_path)

    pose = data["pose_normalized"]
    left_hand = data["left_hand_normalized"]
    right_hand = data["right_hand_normalized"]

    pose_valid = data["pose_valid"]
    left_valid = data["left_hand_valid"]
    right_valid = data["right_hand_valid"]

    suspicious_frames = []
    checked_frames = 0

    frame_details = []

    for frame in range(len(pose)):

        # We only make the strong two-hand comparison
        # when pose + both hands are available.
        if not (
            pose_valid[frame]
            and left_valid[frame]
            and right_valid[frame]
        ):
            continue

        pose_left = pose[
            frame,
            POSE_LEFT_WRIST,
            :3
        ]

        pose_right = pose[
            frame,
            POSE_RIGHT_WRIST,
            :3
        ]

        detected_left = left_hand[
            frame,
            HAND_WRIST,
            :3
        ]

        detected_right = right_hand[
            frame,
            HAND_WRIST,
            :3
        ]

        if (
            np.isnan(pose_left[:2]).any()
            or np.isnan(pose_right[:2]).any()
            or np.isnan(detected_left[:2]).any()
            or np.isnan(detected_right[:2]).any()
        ):
            continue

        checked_frames += 1

        # Current assignment:
        #
        # left hand  -> pose left wrist
        # right hand -> pose right wrist

        normal_cost = (
            distance_2d(
                detected_left,
                pose_left
            )
            +
            distance_2d(
                detected_right,
                pose_right
            )
        )

        # Alternative assignment:
        #
        # left hand  -> pose right wrist
        # right hand -> pose left wrist

        swapped_cost = (
            distance_2d(
                detected_left,
                pose_right
            )
            +
            distance_2d(
                detected_right,
                pose_left
            )
        )

        # Only flag when the swapped assignment is
        # clearly better, not merely slightly better.
        suspicious = (
            swapped_cost + margin
            < normal_cost
        )

        if suspicious:
            suspicious_frames.append(
                frame
            )

        frame_details.append({
            "frame": frame,
            "normal_cost": normal_cost,
            "swapped_cost": swapped_cost,
            "suspicious": suspicious
        })

    runs = consecutive_runs(
        suspicious_frames
    )

    # Single-frame flags can happen due to noise.
    # Consecutive runs are more interesting.
    meaningful_runs = [
        (start, end)
        for start, end in runs
        if (end - start + 1) >= 2
    ]

    if checked_frames > 0:
        suspicious_percent = (
            len(suspicious_frames)
            / checked_frames
            * 100
        )
    else:
        suspicious_percent = 0.0

    return {
        "file": npz_path.name,
        "total_frames": len(pose),
        "checked_frames": checked_frames,
        "suspicious_frames":
            suspicious_frames,
        "suspicious_percent":
            suspicious_percent,
        "runs": meaningful_runs,
        "details": frame_details
    }


def main(gloss):

    input_dir = (
        Path("data/landmarks")
        / gloss
    )

    files = sorted(
        input_dir.glob(
            "*_landmarks.npz"
        )
    )

    if not files:
        raise FileNotFoundError(
            f"No landmark files in {input_dir}"
        )

    output_dir = Path(
        "data/reports/hand_identity"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = []

    print()
    print("==============================")
    print("Hand Identity Check")
    print("==============================")
    print("Gloss:", gloss)
    print("Files:", len(files))
    print()

    for file in files:

        result = analyze_file(file)

        runs_text = "; ".join(
            f"{start}-{end}"
            for start, end
            in result["runs"]
        )

        if runs_text == "":
            runs_text = "-"

        print(
            f"{file.name:<30} "
            f"checked={result['checked_frames']:<4} "
            f"suspicious="
            f"{result['suspicious_percent']:6.2f}% "
            f"runs={runs_text}"
        )

        summary.append({
            "video": file.name,
            "total_frames":
                result["total_frames"],
            "checked_frames":
                result["checked_frames"],
            "suspicious_frames":
                len(
                    result[
                        "suspicious_frames"
                    ]
                ),
            "suspicious_percent":
                round(
                    result[
                        "suspicious_percent"
                    ],
                    2
                ),
            "suspicious_runs":
                runs_text
        })

    output_file = (
        output_dir
        / f"{gloss}_hand_identity.csv"
    )

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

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

    main(args.gloss)