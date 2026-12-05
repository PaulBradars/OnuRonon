#!/usr/bin/env python3
"""Render ExMR joint projections over their original video for visual review."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from scripts.import_exmr_preview import FINGER_BASE_INDEX, TIP_INDEX


def render(video_path, results_path, output_path, contact_sheet=None):
    with np.load(results_path, allow_pickle=False) as data:
        points = data["joints_2d"].copy()
        names = [str(name) for name in data["joint_names"]]
        fps = float(data["fps"])
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count != len(points):
        raise ValueError(f"ExMR has {len(points)} frames; video has {frame_count}")
    if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.2:
        raise ValueError("ExMR and video frame rates differ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 2, height))
    if not writer.isOpened():
        raise OSError(f"Could not open video writer: {output_path}")
    sample_indices = set(np.linspace(0, frame_count - 1, 6, dtype=int))
    samples = []
    for frame_index in range(frame_count):
        ok, source = cap.read()
        if not ok:
            raise ValueError(f"Video ended at frame {frame_index}")
        overlay = source.copy()
        for side, color in (("left", (255, 170, 30)), ("right", (30, 160, 255))):
            body = [names.index(f"{side}_{part}") for part in ("shoulder", "elbow", "wrist")]
            wrist = body[-1]
            chains = [body] + [[wrist, *range(FINGER_BASE_INDEX[side][finger],
                                              FINGER_BASE_INDEX[side][finger] + 3),
                                     TIP_INDEX[side][finger]]
                               for finger in ("thumb", "index", "middle", "ring", "pinky")]
            for chain in chains:
                for first, second in zip(chain, chain[1:]):
                    a, b = points[frame_index, [first, second]]
                    if np.isfinite([*a, *b]).all():
                        cv2.line(overlay, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 3)
                for index in chain:
                    point = points[frame_index, index]
                    if np.isfinite(point).all():
                        cv2.circle(overlay, tuple(np.rint(point).astype(int)), 4, color, -1)
        cv2.putText(overlay, f"ExMR projected joints  {frame_index / fps:.2f}s", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(np.hstack((source, overlay)))
        if frame_index in sample_indices:
            preview = cv2.resize(overlay, (width // 2, height // 2))
            samples.append(preview)
    cap.release()
    writer.release()
    if contact_sheet is not None:
        contact_sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet = np.vstack([np.hstack(samples[:3]), np.hstack(samples[3:])])
        cv2.imwrite(str(contact_sheet), sheet)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path)
    args = parser.parse_args()
    print(render(args.video, args.results, args.output, args.contact_sheet))


if __name__ == "__main__":
    main()
