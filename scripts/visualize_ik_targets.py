
from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


# VRM rest-pose joint positions
# From inspect_vrm_rest_pose.py

REST_LEFT = np.array([
    [0.1338, 1.4044, -0.0299],
    [0.3742, 1.4044, -0.0299],
    [0.6384, 1.4044, -0.0299],
])

REST_RIGHT = np.array([
    [-0.1338, 1.4044, -0.0299],
    [-0.3742, 1.4044, -0.0299],
    [-0.6384, 1.4044, -0.0299],
])


def draw_arm(ax, joints, color, label, style="-"):
    if not np.isfinite(joints).all():
        return

    ax.plot(
        joints[:, 0],
        joints[:, 1],
        joints[:, 2],
        color=color,
        linestyle=style,
        linewidth=2.5,
        label=label
    )

    ax.scatter(
        joints[:, 0],
        joints[:, 1],
        joints[:, 2],
        color=color,
        s=30
    )


def main(input_path):
    path = Path(input_path)

    with np.load(path) as data:
        left = data["left_arm_world"].copy()
        right = data["right_arm_world"].copy()

        left_valid = data["left_valid"].copy()
        right_valid = data["right_valid"].copy()
        timestamps = data["timestamps_ms"].copy()

    # Shared camera limits for all frames.
    points = np.concatenate([
        REST_LEFT,
        REST_RIGHT,
        left.reshape(-1, 3),
        right.reshape(-1, 3),
    ])

    points = points[
        np.isfinite(points).all(axis=1)
    ]

    center = (
        points.min(axis=0)
        + points.max(axis=0)
    ) / 2

    radius = max(
        np.ptp(points, axis=0).max() / 2,
        0.55
    ) * 1.15

    if len(timestamps) > 1:
        delta = np.diff(timestamps)
        delta = delta[delta > 0]
        fps = 1000 / np.median(delta) if len(delta) else 30
    else:
        fps = 30

    fps = float(np.clip(fps, 1, 60))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    def update(frame):
        ax.cla()

        ax.set_xlim(
            center[0] - radius,
            center[0] + radius
        )
        ax.set_ylim(
            center[1] - radius,
            center[1] + radius
        )
        ax.set_zlim(
            center[2] - radius,
            center[2] + radius
        )

        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=15, azim=-70)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        # Avatar's original T-pose
        draw_arm(
            ax, REST_LEFT,
            "gray", "Rest left", "--"
        )
        draw_arm(
            ax, REST_RIGHT,
            "gray", "Rest right", "--"
        )

        # Moving arm targets
        if left_valid[frame]:
            draw_arm(
                ax, left[frame],
                "royalblue", "Moving left"
            )

        if right_valid[frame]:
            draw_arm(
                ax, right[frame],
                "crimson", "Moving right"
            )

        time_s = timestamps[frame] / 1000

        ax.set_title(
            f"VRM Arm Targets\n"
            f"Frame {frame} | {time_s:.2f}s"
        )

        ax.legend(loc="upper right")

    animation = FuncAnimation(
        fig,
        update,
        frames=len(timestamps),
        interval=1000 / fps,
        blit=False
    )

    output = (
        Path("data/processed/ik_viz/LOVE")
        / "video01_ik_preview.mp4"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Rendering:", output)

    animation.save(
        str(output),
        writer=FFMpegWriter(
            fps=fps,
            bitrate=3000
        )
    )

    plt.close(fig)

    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    args = parser.parse_args()
    main(args.input)
