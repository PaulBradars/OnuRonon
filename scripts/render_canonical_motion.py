from pathlib import Path
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


# ---------------------------------
# MediaPipe pose landmark indices
# ---------------------------------

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14

LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_HIP = 23
RIGHT_HIP = 24


POSE_CONNECTIONS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),

    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),

    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),

    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),

    (LEFT_HIP, RIGHT_HIP)
]


# ---------------------------------
# MediaPipe hand connections
# ---------------------------------

HAND_CONNECTIONS = [

    # Thumb
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),

    # Index
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),

    # Middle
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),

    # Ring
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),

    # Pinky
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),

    # Palm
    (5, 9),
    (9, 13),
    (13, 17)
]


def get_equal_limits(points, padding=0.15):
    """
    Calculate fixed equal-size XYZ limits for
    the entire animation.

    This prevents the camera from resizing
    every frame.
    """

    finite_points = points[
        np.all(
            np.isfinite(points),
            axis=-1
        )
    ]

    if len(finite_points) == 0:
        return (
            (-1, 1),
            (-1, 1),
            (-1, 1)
        )

    minimum = np.min(
        finite_points,
        axis=0
    )

    maximum = np.max(
        finite_points,
        axis=0
    )

    center = (
        minimum + maximum
    ) / 2.0

    ranges = (
        maximum - minimum
    )

    half_size = (
        np.max(ranges) / 2.0
    )

    if half_size < 1e-6:
        half_size = 1.0

    half_size *= (
        1.0 + padding
    )

    return (
        (
            center[0] - half_size,
            center[0] + half_size
        ),
        (
            center[1] - half_size,
            center[1] + half_size
        ),
        (
            center[2] - half_size,
            center[2] + half_size
        )
    )


def setup_axis(
    ax,
    title,
    limits
):

    ax.set_title(title)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_xlim(
        limits[0]
    )

    ax.set_ylim(
        limits[1]
    )

    ax.set_zlim(
        limits[2]
    )

    # Fixed viewing angle
    ax.view_init(
        elev=15,
        azim=-70
    )


def draw_skeleton(
    ax,
    points,
    connections
):

    valid = np.all(
        np.isfinite(points),
        axis=1
    )

    valid_points = points[
        valid
    ]

    if len(valid_points) > 0:

        ax.scatter(
            valid_points[:, 0],
            valid_points[:, 1],
            valid_points[:, 2],
            s=15
        )

    for start, end in connections:

        p1 = points[start]
        p2 = points[end]

        if (
            not np.all(
                np.isfinite(p1)
            )
            or
            not np.all(
                np.isfinite(p2)
            )
        ):
            continue

        ax.plot(
            [
                p1[0],
                p2[0]
            ],
            [
                p1[1],
                p2[1]
            ],
            [
                p1[2],
                p2[2]
            ]
        )


def main(
    input_path,
    output_path=None
):

    input_path = Path(
        input_path
    )

    if not input_path.exists():
        raise FileNotFoundError(
            input_path
        )

    data = np.load(
        input_path
    )

    pose = data[
        "pose_body_canonical"
    ]

    left_hand = data[
        "left_hand_canonical"
    ]

    right_hand = data[
        "right_hand_canonical"
    ]

    pose_valid = data[
        "pose_canonical_valid"
    ]

    left_valid = data[
        "left_hand_valid"
    ]

    right_valid = data[
        "right_hand_valid"
    ]

    timestamps = data[
        "timestamps_ms"
    ]

    total_frames = len(
        timestamps
    )

    # ---------------------------------
    # Calculate playback FPS
    # ---------------------------------

    if len(timestamps) > 1:

        differences = np.diff(
            timestamps
        )

        median_difference = np.median(
            differences
        )

        fps = (
            1000.0
            / median_difference
        )

    else:
        fps = 30.0

    # Limit to sensible output FPS
    fps = float(
        np.clip(
            fps,
            1,
            60
        )
    )

    # ---------------------------------
    # Fixed axis ranges
    # ---------------------------------

    body_limits = get_equal_limits(
        pose
    )

    left_limits = get_equal_limits(
        left_hand
    )

    right_limits = get_equal_limits(
        right_hand
    )

    # ---------------------------------
    # Figure
    # ---------------------------------

    fig = plt.figure(
        figsize=(15, 5)
    )

    body_ax = fig.add_subplot(
        1,
        3,
        1,
        projection="3d"
    )

    left_ax = fig.add_subplot(
        1,
        3,
        2,
        projection="3d"
    )

    right_ax = fig.add_subplot(
        1,
        3,
        3,
        projection="3d"
    )


    def update(frame):

        body_ax.cla()
        left_ax.cla()
        right_ax.cla()

        setup_axis(
            body_ax,
            f"Canonical Body\nFrame {frame}",
            body_limits
        )

        setup_axis(
            left_ax,
            "Left Canonical Hand",
            left_limits
        )

        setup_axis(
            right_ax,
            "Right Canonical Hand",
            right_limits
        )

        # -------------------------
        # BODY
        # -------------------------

        if pose_valid[frame]:

            draw_skeleton(
                body_ax,
                pose[frame],
                POSE_CONNECTIONS
            )

        # -------------------------
        # LEFT HAND
        # -------------------------

        if left_valid[frame]:

            draw_skeleton(
                left_ax,
                left_hand[frame],
                HAND_CONNECTIONS
            )

        else:

            left_ax.text2D(
                0.25,
                0.5,
                "HAND UNAVAILABLE",
                transform=
                    left_ax.transAxes
            )

        # -------------------------
        # RIGHT HAND
        # -------------------------

        if right_valid[frame]:

            draw_skeleton(
                right_ax,
                right_hand[frame],
                HAND_CONNECTIONS
            )

        else:

            right_ax.text2D(
                0.25,
                0.5,
                "HAND UNAVAILABLE",
                transform=
                    right_ax.transAxes
            )

        time_seconds = (
            timestamps[frame]
            / 1000.0
        )

        fig.suptitle(
            f"LOVE / video01 | "
            f"{time_seconds:.2f} s"
        )

        return []


    animation = FuncAnimation(

        fig,

        update,

        frames=total_frames,

        interval=(
            1000.0 / fps
        ),

        blit=False
    )

    # ---------------------------------
    # Output
    # ---------------------------------

    if output_path is None:

        gloss = str(
            data["gloss"]
        )

        video_name = (
            input_path.stem
            .replace(
                "_canonical_motion",
                ""
            )
        )

        output_dir = (
            Path(
                "data/processed/"
                "canonical_viz"
            )
            / gloss
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path = (
            output_dir
            / f"{video_name}"
              "_canonical_motion.mp4"
        )

    else:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    print()
    print("==============================")
    print("Canonical Motion Rendering")
    print("==============================")

    print(
        "Input:",
        input_path
    )

    print(
        "Frames:",
        total_frames
    )

    print(
        "Playback FPS:",
        round(fps, 2)
    )

    print()
    print(
        "Saving:",
        output_path
    )

    writer = FFMpegWriter(
        fps=fps,
        bitrate=3000
    )

    animation.save(
        output_path,
        writer=writer
    )

    plt.close(fig)

    print()
    print("Rendering complete.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    main(
        args.input,
        args.output
    )