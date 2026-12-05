#!/usr/bin/env python3
"""Render source video beside three Phase 3 pose-world variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


JOINTS = (11, 12, 13, 14, 15, 16, 23, 24)
EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
PANEL_WIDTH, PANEL_HEIGHT = 640, 360
COLORS = {"left": (255, 170, 60), "right": (80, 190, 255), "body": (190, 190, 190)}


def fit_video(frame: np.ndarray) -> np.ndarray:
    canvas = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 24, dtype=np.uint8)
    scale = min(PANEL_WIDTH / frame.shape[1], PANEL_HEIGHT / frame.shape[0])
    width, height = round(frame.shape[1] * scale), round(frame.shape[0] * scale)
    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    x, y = (PANEL_WIDTH - width) // 2, (PANEL_HEIGHT - height) // 2
    canvas[y:y + height, x:x + width] = resized
    return canvas


def projection_bounds(poses: tuple[np.ndarray, ...]) -> tuple[np.ndarray, float]:
    points = np.concatenate([pose[:, JOINTS, :2].reshape(-1, 2) for pose in poses])
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("No finite pose-world joints to render")
    low, high = np.percentile(points, [1, 99], axis=0)
    center = (low + high) / 2
    radius = max(float(np.max(high - low)) / 2, 0.1) * 1.25
    return center, radius


def draw_pose(pose: np.ndarray, title: str, center: np.ndarray, radius: float) -> np.ndarray:
    panel = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), (33, 39, 45), dtype=np.uint8)
    scale = min((PANEL_WIDTH - 80) / (2 * radius), (PANEL_HEIGHT - 80) / (2 * radius))

    def project(joint: int) -> tuple[int, int] | None:
        x, y = pose[joint, :2]
        if not np.isfinite([x, y]).all():
            return None
        return round(PANEL_WIDTH / 2 + (x - center[0]) * scale), round(PANEL_HEIGHT / 2 - (y - center[1]) * scale)

    for a, b in EDGES:
        first, second = project(a), project(b)
        if first is None or second is None:
            continue
        side = "left" if a in (11, 13, 15) and b in (11, 13, 15) else "right" if a in (12, 14, 16) and b in (12, 14, 16) else "body"
        cv2.line(panel, first, second, COLORS[side], 2, cv2.LINE_AA)
    for joint in JOINTS:
        point = project(joint)
        if point is not None:
            color = COLORS["left"] if joint in (11, 13, 15) else COLORS["right"] if joint in (12, 14, 16) else COLORS["body"]
            cv2.circle(panel, point, 5 if joint in (15, 16) else 3, color, -1, cv2.LINE_AA)
    cv2.putText(panel, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    return panel


def render(input_file: Path, video_file: Path, output_file: Path) -> None:
    with np.load(input_file, allow_pickle=False) as data:
        required = ("pose_world", "pose_world_reconstructed", "pose_world_arm_constrained_candidate", "timestamps_ms")
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"Missing arrays: {', '.join(missing)}")
        original, reconstructed, candidate = (data[name][:, :, :3] for name in required[:3])
        timestamps = data["timestamps_ms"]
    if not (len(original) == len(reconstructed) == len(candidate) == len(timestamps)):
        raise ValueError("Pose and timestamp frame counts do not match")
    center, radius = projection_bounds((original, reconstructed, candidate))
    capture = cv2.VideoCapture(str(video_file))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open source video: {video_file}")
    positive_intervals = np.diff(timestamps)
    positive_intervals = positive_intervals[positive_intervals > 0]
    fps = float(1000 / np.median(positive_intervals)) if len(positive_intervals) else float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    output_file.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (PANEL_WIDTH * 2, PANEL_HEIGHT * 2))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_file}")
    try:
        for frame in range(len(timestamps)):
            ok, image = capture.read()
            source = fit_video(image) if ok else np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 24, dtype=np.uint8)
            cv2.putText(source, "Source video", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
            raw = draw_pose(original[frame], "Original pose world", center, radius)
            filtered = draw_pose(reconstructed[frame], "Reconstructed pose world", center, radius)
            constrained = draw_pose(candidate[frame], "Fixed-length candidate", center, radius)
            left_shift = float(np.linalg.norm(candidate[frame, 15] - reconstructed[frame, 15])) * 100
            right_shift = float(np.linalg.norm(candidate[frame, 16] - reconstructed[frame, 16])) * 100
            label = f"Frame {frame}  |  Candidate wrist shift: L {left_shift:.1f} cm, R {right_shift:.1f} cm"
            cv2.putText(constrained, label, (14, PANEL_HEIGHT - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(np.vstack((np.hstack((source, raw)), np.hstack((filtered, constrained)))))
    finally:
        writer.release()
        capture.release()
    print(f"Saved: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Phase 3 reconstructed NPZ")
    parser.add_argument("--video", type=Path, help="Source MP4; defaults to dataset/raw/<GLOSS>/<VIDEO>.mp4")
    parser.add_argument("--output", type=Path, help="Output MP4; defaults under data/quality_reports/reconstruction_v1/audit")
    args = parser.parse_args()
    gloss = args.input.parent.name
    video_name = args.input.stem.removesuffix("_landmarks_reconstructed")
    video = args.video or Path("dataset/raw") / gloss / f"{video_name}.mp4"
    output = args.output or Path("data/quality_reports/reconstruction_v1/audit") / gloss / f"{video_name}_audit.mp4"
    render(args.input, video, output)


if __name__ == "__main__":
    main()
