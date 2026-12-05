from pathlib import Path
import csv
import argparse


def create_review_status(gloss):

    qc_file = Path(
        f"data/reports/landmark_qc/{gloss}_qc_summary.csv"
    )

    if not qc_file.exists():
        raise FileNotFoundError(qc_file)

    output_dir = Path("data/metadata")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{gloss}_review_status.csv"
    )

    rows = []

    with open(
        qc_file,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            rows.append({
                "video": row["video"],
                "automatic_status": row["status"],
                "manual_status": "",
                "reason": ""
            })

    fields = [
        "video",
        "automatic_status",
        "manual_status",
        "reason"
    ]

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
    print("Review file created")
    print("-------------------")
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

    create_review_status(
        args.gloss
    )
    