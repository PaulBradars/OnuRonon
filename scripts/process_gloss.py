from pathlib import Path
import argparse

from extract_landmarks import process_video


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def process_gloss(gloss, pose_model, hand_model):

    input_dir = Path("dataset/raw") / gloss

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Gloss folder not found: {input_dir}"
        )

    videos = sorted([
        p for p in input_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTENSIONS
    ])

    if not videos:
        print("No videos found.")
        return

    print()
    print("==============================")
    print("Gloss:", gloss)
    print("Videos found:", len(videos))
    print("==============================")

    success = 0
    failed = []

    for index, video in enumerate(videos, start=1):

        print()
        print(
            f"[{index}/{len(videos)}] "
            f"Processing {video.name}"
        )

        # Skip if already extracted
        output_file = (
            Path("data/landmarks")
            / gloss
            / f"{video.stem}_landmarks.npz"
        )

        if output_file.exists():
            print("Already exists — skipping.")
            success += 1
            continue

        try:

            process_video(
                video,
                pose_model,
                hand_model
            )

            success += 1

        except Exception as e:

            print("FAILED:", e)

            failed.append(
                {
                    "video": video.name,
                    "error": str(e)
                }
            )

    print()
    print("==============================")
    print("Finished")
    print("==============================")
    print("Successful:", success)
    print("Failed:", len(failed))

    if failed:

        print()
        print("Failed videos:")

        for item in failed:
            print(
                item["video"],
                "->",
                item["error"]
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gloss",
        required=True,
        help="Gloss folder name, e.g. LOVE"
    )

    parser.add_argument(
        "--pose-model",
        default="models/pose_landmarker_full.task"
    )

    parser.add_argument(
        "--hand-model",
        default="models/hand_landmarker.task"
    )

    args = parser.parse_args()

    process_gloss(
        args.gloss,
        args.pose_model,
        args.hand_model
    )