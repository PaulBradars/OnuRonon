from pathlib import Path
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
]


def draw_pose(ax, pose, color):
    for a, b in CONNECTIONS:
        p1, p2 = pose[a], pose[b]

        if not (
            np.isfinite(p1).all()
            and np.isfinite(p2).all()
        ):
            continue

        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            [p1[2], p2[2]],
            color=color,
            linewidth=2
        )

    ids = sorted(set(
        i for pair in CONNECTIONS for i in pair
    ))

    pts = pose[ids]
    valid = np.isfinite(pts).all(axis=1)

    ax.scatter(
        pts[valid, 0],
        pts[valid, 1],
        pts[valid, 2],
        color=color,
        s=20
    )


def main(input_file):
    input_file = Path(input_file)
    data = np.load(input_file)

    original = data["pose_body_canonical"]
    corrected = data["pose_body_constrained"]
    timestamps = data["timestamps_ms"]

    # Use the same limits for both poses throughout the animation.
    points = np.concatenate([original, corrected], axis=0).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError("No finite pose points to render")

    center = (
        points.min(axis=0) +
        points.max(axis=0)
    ) / 2

    radius = max(
        np.ptp(points, axis=0).max() / 2,
        0.5
    ) * 1.1

    frame_intervals = np.diff(timestamps)
    frame_intervals = frame_intervals[
        np.isfinite(frame_intervals) & (frame_intervals > 0)
    ]
    if len(frame_intervals) == 0:
        raise ValueError("At least two increasing timestamps are required")
    fps = 1000 / np.median(frame_intervals)

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")

    def update(frame):
        for ax in (ax1, ax2):
            ax.cla()
            ax.set_xlim(center[0]-radius, center[0]+radius)
            ax.set_ylim(center[1]-radius, center[1]+radius)
            ax.set_zlim(center[2]-radius, center[2]+radius)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=15, azim=-70)

        draw_pose(ax1, original[frame], "royalblue")
        draw_pose(ax2, corrected[frame], "seagreen")

        ax1.set_title("Original canonical pose")
        ax2.set_title("Fixed-forearm candidate")

        left_cm = (
            np.linalg.norm(
                corrected[frame, 15] -
                original[frame, 15]
            ) * float(data["body_scale_m"]) * 100
        )

        right_cm = (
            np.linalg.norm(
                corrected[frame, 16] -
                original[frame, 16]
            ) * float(data["body_scale_m"]) * 100
        )

        fig.suptitle(
            f"Frame {frame} | "
            f"L wrist shift: {left_cm:.2f} cm | "
            f"R wrist shift: {right_cm:.2f} cm"
        )

    output = (
        Path("data/processed/constrained_viz")
        / str(data["gloss"])
        / f"{input_file.stem.removesuffix('_constrained')}_comparison.mp4"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:
        if FFMpegWriter.isAvailable():
            animation = FuncAnimation(
                fig,
                update,
                frames=len(timestamps),
                interval=1000 / fps
            )
            animation.save(str(output), writer=FFMpegWriter(fps=fps))
        else:
            import cv2

            # OpenCV is a project dependency and can encode MP4 without FFmpeg
            # being installed as a separate executable.
            fig.canvas.draw()
            width, height = fig.canvas.get_width_height()
            writer = cv2.VideoWriter(
                str(output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps),
                (width, height),
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Could not open MP4 output: {output}")

            try:
                for frame in range(len(timestamps)):
                    update(frame)
                    fig.canvas.draw()
                    rgba = np.asarray(fig.canvas.buffer_rgba())
                    writer.write(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
            finally:
                writer.release()
    finally:
        plt.close(fig)

    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    main(args.input)
