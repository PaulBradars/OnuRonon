"""Source overlay, landmark-only MP4, and wrist diagnostics."""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .temporal_tracking import interpolate_short_gaps

POSE_EDGES = [(edge.start, edge.end) for edge in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS]
HAND_EDGES = [(edge.start, edge.end) for edge in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS]
COLORS = {"pose": (40, 190, 40), "left_hand": (240, 100, 30), "right_hand": (30, 80, 240)}


def _point(xyz, valid, index, width, height, offset=(0, 0), scale=1):
    if index >= len(valid) or not valid[index]:
        return None
    x, y = xyz[index, :2]
    return (int(offset[0] + x * width * scale), int(offset[1] + y * height * scale))


def draw_landmarks(canvas: np.ndarray, frame: dict, index: int, timestamp: float, face: bool = False,
                   diagnostic: bool = False) -> np.ndarray:
    height, width = canvas.shape[:2]
    for part, edges in (("pose", POSE_EDGES), ("left_hand", HAND_EDGES), ("right_hand", HAND_EDGES)):
        xyz, valid = frame[f"{part}_image_xyz"], frame[f"{part}_valid"]
        color = COLORS[part]
        for start, end in edges:
            a = _point(xyz, valid, start, width, height)
            b = _point(xyz, valid, end, width, height)
            if a and b:
                cv2.line(canvas, a, b, color, 2)
        for landmark in np.flatnonzero(valid):
            point = _point(xyz, valid, int(landmark), width, height)
            if point:
                cv2.circle(canvas, point, 3 if part != "pose" else 2, color, -1)
    if face and "face_valid" in frame:
        for landmark in np.flatnonzero(frame["face_valid"]):
            point = _point(frame["face_image_xyz"], frame["face_valid"], int(landmark), width, height)
            if point:
                cv2.circle(canvas, point, 1, (180, 80, 180), -1)
    status = " ".join(f"{part}:{'Y' if frame[f'{part}_valid'].any() else 'N'}" for part in ("pose", "left_hand", "right_hand"))
    label = f"frame {index}  {timestamp:.3f}s  {status}"
    cv2.rectangle(canvas, (0, 0), (min(width, 760), 34), (255, 255, 255) if diagnostic else (0, 0, 0), -1)
    cv2.putText(canvas, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0) if diagnostic else (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def open_writer(path: Path, fps: float, width: int, height: int):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create MP4: {path}")
    return writer


def diagnostic_video(path: Path, arrays: dict, fps: float, width: int, height: int,
                     interpolate_gap: int = 0) -> None:
    diagnostic = dict(arrays)
    if interpolate_gap:
        for part in ("pose", "left_hand", "right_hand"):
            xyz, filled = interpolate_short_gaps(arrays[f"{part}_image_xyz"],
                                                  arrays[f"{part}_valid"], interpolate_gap)
            diagnostic[f"{part}_image_xyz"] = xyz
            diagnostic[f"{part}_valid"] = arrays[f"{part}_valid"] | filled
    writer = open_writer(path, fps, width, height)
    try:
        for index, timestamp in enumerate(diagnostic["timestamps"]):
            canvas = np.full((height, width, 3), 255, dtype=np.uint8)
            frame = {key: value[index] for key, value in diagnostic.items()
                     if key.endswith("_image_xyz") or key.endswith("_valid")}
            writer.write(draw_landmarks(canvas, frame, index, float(timestamp), "face_valid" in arrays, True))
    finally:
        writer.release()


def wrist_plot(path: Path, arrays: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    time = arrays["timestamps"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for part, color in (("left_hand", "tab:blue"), ("right_hand", "tab:red")):
        xyz = arrays[f"{part}_image_xyz"][:, 0, :2].copy()
        xyz[~arrays[f"{part}_valid"][:, 0]] = np.nan
        ax.plot(time, xyz[:, 0], color=color, label=f"{part} wrist x")
        ax.plot(time, xyz[:, 1], color=color, linestyle="--", label=f"{part} wrist y")
    ax.set(xlabel="Source timestamp (s)", ylabel="Normalized image coordinate", title="Wrist trajectories")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
