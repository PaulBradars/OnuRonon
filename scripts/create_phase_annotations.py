from pathlib import Path
import argparse
import csv
import numpy as np


def create_template(gloss):
    landmark_dir = Path("data/landmarks") / gloss

    if not landmark_dir.exists():
        raise FileNotFoundError(
            f"Landmark directory not found: {landmark_dir}"
        )

    files = sorted(
        landmark_dir.glob("*_landmarks.npz")
    )

    if not files:
        print("No landmark files found.")
        return

    output_dir = Path("data/metadata")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{gloss}_phase_annotations.csv"
    )

    fields = [
        "gloss",
        "video",
        "total_frames",

        "preparation_start",
        "stroke_start",

        "hold_start",
        "hold_end",

        "stroke_end",
        "release_end",

        "notes"
    ]

    rows = []

    for file in files:
        data = np.load(file)

        total_frames = len(
            data["timestamps_ms"]
        )

        source_video = str(
            data["source_video"]
        )

        rows.append({
            "gloss": gloss,
            "video": Path(source_video).name,
            "total_frames": total_frames,

            "preparation_start": "",
            "stroke_start": "",

            "hold_start": "",
            "hold_end": "",

            "stroke_end": "",
            "release_end": "",

            "notes": ""
        })

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Annotation template created")
    print("---------------------------")
    print("Gloss:", gloss)
    print("Videos:", len(rows))
    print("Saved:", output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gloss",
        required=True
    )

    args = parser.parse_args()

    create_template(
        args.gloss
    )