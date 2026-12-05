#!/usr/bin/env python3
"""Export browsable v4 previews for every available retargeted recording."""
import argparse
import csv
import json
from pathlib import Path

from scripts.export_motion_v2_preview import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-root", type=Path, action="append", default=[])
    parser.add_argument("--hand-root", type=Path, default=Path("data/processed/hand_retarget_v4_palm"))
    parser.add_argument("--public-root", type=Path, default=Path("frontend/public/previews_image_aligned_v4"))
    parser.add_argument("--quality-csv", type=Path,
                        default=Path("data/quality_reports/v4_full_summary/recordings.csv"))
    parser.add_argument("--stabilization-csv", type=Path,
                        default=Path("data/quality_reports/v5_stabilized/recordings.csv"))
    args = parser.parse_args()
    motion_roots = args.motion_root or [Path("data/processed/motion_v2_corrected"),
                                        Path("data/processed/motion_v4_full")]
    entries = []
    errors = []
    for hand in sorted(args.hand_root.glob("*/*_hand_retarget_v2.npz")):
        gloss = hand.parent.name
        video = hand.stem.removesuffix("_hand_retarget_v2")
        motion = next((candidate for root in motion_roots
                       if (candidate := root / gloss / f"{video}_motion_v2.npz").is_file()),
                      motion_roots[0] / gloss / f"{video}_motion_v2.npz")
        try:
            export(motion, args.public_root, hand_retarget=hand,
                   min_hand_valid_rate=0.6, link_video=True)
            entries.append(f"{gloss}/{video}")
        except (OSError, ValueError, KeyError) as exc:
            errors.append({"gloss": gloss, "video": video, "error": str(exc)})
            print("ERROR", gloss, video, exc, flush=True)
        if (len(entries) + len(errors)) % 50 == 0:
            print(f"Exported {len(entries)} previews; {len(errors)} errors", flush=True)
    args.public_root.mkdir(parents=True, exist_ok=True)
    (args.public_root / "index.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    (args.public_root / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    if args.quality_csv.exists():
        with args.quality_csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        quality = {f"{row['gloss']}/{row['video']}": {
            "frames": int(row["frames"]) if row["frames"] else 0,
            "leftWristRate": float(row["left_wrist_rate"]) if row["left_wrist_rate"] else 0,
            "rightWristRate": float(row["right_wrist_rate"]) if row["right_wrist_rate"] else 0,
            "leftFingerRate": float(row["left_finger_rate"]) if row["left_finger_rate"] else 0,
            "rightFingerRate": float(row["right_finger_rate"]) if row["right_finger_rate"] else 0,
            "leftJumps": int(row["left_jumps_over_60"]),
            "rightJumps": int(row["right_jumps_over_60"]),
            "reviewFlag": row["review_flag"] == "True",
        } for row in rows if f"{row['gloss']}/{row['video']}" in entries}
        if args.stabilization_csv.is_file():
            with args.stabilization_csv.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    name = f"{row['gloss']}/{row['video']}"
                    if name in quality:
                        for side in ("left", "right"):
                            quality[name][f"{side}V5Jumps"] = int(row[f"{side}_jumps_after"])
                            quality[name][f"{side}RepairedFrames"] = int(row[f"{side}_jump_frames_repaired"])
        (args.public_root / "quality.json").write_text(json.dumps(quality), encoding="utf-8")
    print(f"Finished: {len(entries)} previews; {len(errors)} errors", flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
