#!/usr/bin/env python3
"""Render source, raw/corrected image landmarks, and avatar-space arm targets."""
import argparse
from pathlib import Path

import cv2
import numpy as np


COLORS = {"left": (255, 150, 0), "right": (0, 60, 255)}
POSE_WRIST = {"left": 15, "right": 16}
PANEL_W, PANEL_H = 360, 640


def letterbox(frame):
    h, w = frame.shape[:2]
    scale = min(PANEL_W / w, PANEL_H / h)
    size = (round(w * scale), round(h * scale))
    image = np.full((PANEL_H, PANEL_W, 3), 24, np.uint8)
    resized = cv2.resize(frame, size)
    x, y = (PANEL_W - size[0]) // 2, (PANEL_H - size[1]) // 2
    image[y:y + size[1], x:x + size[0]] = resized
    return image, scale, x, y


def draw_image_landmarks(frame, data, t, title):
    panel, scale, offset_x, offset_y = letterbox(frame)
    h, w = frame.shape[:2]
    cv2.putText(panel, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    for side in ("left", "right"):
        color = COLORS[side]
        pose = data["pose_normalized"][t, POSE_WRIST[side], :2]
        hand = data[f"{side}_hand_normalized"][t, :, :2]
        def pixel(xy):
            return (round(offset_x + xy[0] * w * scale), round(offset_y + xy[1] * h * scale))
        if np.isfinite(pose).all():
            cv2.circle(panel, pixel(pose), 8, color, 2)
        if data[f"{side}_hand_valid"][t] and np.isfinite(hand).all():
            for i in (0, 4, 8, 12, 16, 20):
                cv2.circle(panel, pixel(hand[i]), 4, color, -1)
            if np.isfinite(pose).all():
                cv2.line(panel, pixel(pose), pixel(hand[0]), color, 1)
    return panel


def arm_panel(motion, corrected, orientation, t):
    panel = np.full((PANEL_H, PANEL_W, 3), 30, np.uint8)
    cv2.putText(panel, "Avatar-space arm targets", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(panel, "X right / Y up (meters)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (200, 200, 200), 1)
    center = np.array([PANEL_W / 2, PANEL_H * 0.58])
    for side in ("left", "right"):
        arm = motion[f"{side}_avatar_arm_targets"][t]
        if np.isfinite(arm).all():
            xy = np.column_stack((center[0] + arm[:, 0] * 360, center[1] - (arm[:, 1] - 1.2) * 360)).astype(int)
            cv2.polylines(panel, [xy], False, COLORS[side], 3)
            for point in xy:
                cv2.circle(panel, tuple(point), 5, COLORS[side], -1)
    texts = [f"Frame {t}  {motion['timestamps_ms'][t]} ms",
             f"Identity corrected: {bool(corrected['hand_identity_changed'][t])}",
             f"Assignment ambiguous: {bool(corrected['hand_identity_ambiguous'][t])}"]
    for side in ("left", "right"):
        pose = corrected["pose_normalized"][t, POSE_WRIST[side], :2]
        raw = corrected[f"{side}_hand_normalized_raw"][t, 0, :2]
        fixed = corrected[f"{side}_hand_normalized"][t, 0, :2]
        resolution = np.array([corrected["width"], corrected["height"]], float)
        old_error = np.linalg.norm((raw - pose) * resolution) if np.isfinite([raw, pose]).all() else np.nan
        new_error = np.linalg.norm((fixed - pose) * resolution) if np.isfinite([fixed, pose]).all() else np.nan
        texts.append(f"{side}: wrist 2D {old_error:.1f} -> {new_error:.1f} px")
        texts.append(f"{side}: orientation {'accepted' if orientation[f'{side}_orientation_accepted'][t] else 'missing/flagged'}")
    y = 85
    for item in texts:
        cv2.putText(panel, item, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        y += 24
    return panel


def render(raw_path, corrected_path, motion_path, orientation_path, output_path):
    with np.load(raw_path, allow_pickle=False) as raw, np.load(corrected_path, allow_pickle=False) as corrected, \
         np.load(motion_path, allow_pickle=False) as motion, np.load(orientation_path, allow_pickle=False) as orientation:
        if not (np.array_equal(raw["timestamps_ms"], corrected["timestamps_ms"])
                and np.array_equal(raw["timestamps_ms"], motion["timestamps_ms"])
                and np.array_equal(raw["timestamps_ms"], orientation["timestamps_ms"])):
            raise ValueError("Input timestamps differ")
        cap = cv2.VideoCapture(str(raw["source_video"]))
        if not cap.isOpened():
            raise FileNotFoundError(str(raw["source_video"]))
        fps = float(raw["fps"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(output_path)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (PANEL_W * 4, PANEL_H))
        if not writer.isOpened():
            raise RuntimeError("Cannot open audit video writer")
        try:
            for t in range(len(raw["timestamps_ms"])):
                okay, frame = cap.read()
                if not okay:
                    raise ValueError(f"Source video ended at frame {t}")
                source, _, _, _ = letterbox(frame)
                cv2.putText(source, "Source video", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                panels = [source, draw_image_landmarks(frame, raw, t, "Raw 2D landmarks"),
                          draw_image_landmarks(frame, corrected, t, "Identity corrected"),
                          arm_panel(motion, corrected, orientation, t)]
                writer.write(cv2.hconcat(panels))
        finally:
            cap.release()
            writer.release()
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "corrected", "motion", "orientation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(render(args.raw, args.corrected, args.motion, args.orientation, args.output))


if __name__ == "__main__":
    main()
