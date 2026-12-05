from pathlib import Path
import argparse
import numpy as np


# -----------------------------
# MediaPipe landmark indices
# -----------------------------

HAND_WRIST = 0
HAND_THUMB_TIP = 4
HAND_INDEX_TIP = 8
HAND_PINKY_TIP = 20

POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

POSE_LEFT_PINKY = 17
POSE_RIGHT_PINKY = 18

POSE_LEFT_INDEX = 19
POSE_RIGHT_INDEX = 20

POSE_LEFT_THUMB = 21
POSE_RIGHT_THUMB = 22


def build_attached_hand(
    hand_world,
    hand_usable,
    pose_world,
    pose_usable,
    pose_wrist_index
):
    """
    Convert hand-world coordinates into
    wrist-centered local coordinates and
    attach them to the corresponding Pose wrist.

    Returns:
        hand_local:    (T, 21, 3)
        hand_attached: (T, 21, 3)
    """

    frames = len(hand_world)

    hand_local = np.full(
        (frames, 21, 3),
        np.nan,
        dtype=np.float32
    )

    hand_attached = np.full(
        (frames, 21, 3),
        np.nan,
        dtype=np.float32
    )

    for frame in range(frames):

        if not hand_usable[frame]:
            continue

        if not pose_usable[frame]:
            continue

        hand_xyz = hand_world[
            frame,
            :,
            :3
        ]

        pose_wrist = pose_world[
            frame,
            pose_wrist_index,
            :3
        ]

        if np.isnan(hand_xyz).any():
            continue

        if np.isnan(pose_wrist).any():
            continue

        hand_wrist = hand_xyz[
            HAND_WRIST
        ]

        # Hand relative to its own wrist
        local = (
            hand_xyz
            - hand_wrist
        )

        # Move that wrist to the Pose wrist
        attached = (
            local
            + pose_wrist
        )

        hand_local[frame] = local
        hand_attached[frame] = attached

    return (
        hand_local,
        hand_attached
    )


def calculate_attachment_error(
    attached_hand,
    hand_usable,
    pose_world,
    pose_usable,
    side
):
    """
    Compare detailed Hand Landmarker points
    against Pose Landmarker's coarse
    thumb/index/pinky points.

    This is diagnostic only.
    """

    frames = len(attached_hand)

    error = np.full(
        frames,
        np.nan,
        dtype=np.float32
    )

    if side == "left":

        pairs = [
            (
                HAND_THUMB_TIP,
                POSE_LEFT_THUMB
            ),
            (
                HAND_INDEX_TIP,
                POSE_LEFT_INDEX
            ),
            (
                HAND_PINKY_TIP,
                POSE_LEFT_PINKY
            )
        ]

    elif side == "right":

        pairs = [
            (
                HAND_THUMB_TIP,
                POSE_RIGHT_THUMB
            ),
            (
                HAND_INDEX_TIP,
                POSE_RIGHT_INDEX
            ),
            (
                HAND_PINKY_TIP,
                POSE_RIGHT_PINKY
            )
        ]

    else:
        raise ValueError(
            "side must be left or right"
        )

    for frame in range(frames):

        if not hand_usable[frame]:
            continue

        if not pose_usable[frame]:
            continue

        frame_errors = []

        for hand_index, pose_index in pairs:

            hand_point = attached_hand[
                frame,
                hand_index
            ]

            pose_point = pose_world[
                frame,
                pose_index,
                :3
            ]

            if (
                np.isnan(hand_point).any()
                or
                np.isnan(pose_point).any()
            ):
                continue

            distance = np.linalg.norm(
                hand_point
                - pose_point
            )

            frame_errors.append(
                distance
            )

        if frame_errors:

            error[frame] = float(
                np.mean(frame_errors)
            )

    return error


def print_error_stats(
    name,
    errors
):

    valid = errors[
        np.isfinite(errors)
    ]

    print()
    print(name)

    if len(valid) == 0:
        print("  No comparable frames")
        return

    print(
        "  Frames compared:",
        len(valid)
    )

    print(
        "  Median error:",
        f"{np.median(valid) * 100:.2f} cm"
    )

    print(
        "  Mean error:",
        f"{np.mean(valid) * 100:.2f} cm"
    )

    print(
        "  90th percentile:",
        f"{np.percentile(valid, 90) * 100:.2f} cm"
    )

    print(
        "  Maximum:",
        f"{np.max(valid) * 100:.2f} cm"
    )


def process_file(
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

    gloss = str(
        data["gloss"]
    )

    pose_world = data[
        "pose_world"
    ]

    left_world = data[
        "left_hand_world"
    ]

    right_world = data[
        "right_hand_world"
    ]

    # Cleaned files contain *_usable.
    # Fall back to *_valid if necessary.

    pose_usable = (
        data["pose_usable"]
        if "pose_usable" in data.files
        else data["pose_valid"]
    )

    left_usable = (
        data["left_hand_usable"]
        if "left_hand_usable" in data.files
        else data["left_hand_valid"]
    )

    right_usable = (
        data["right_hand_usable"]
        if "right_hand_usable" in data.files
        else data["right_hand_valid"]
    )

    (
        left_local,
        left_attached
    ) = build_attached_hand(
        left_world,
        left_usable,
        pose_world,
        pose_usable,
        POSE_LEFT_WRIST
    )

    (
        right_local,
        right_attached
    ) = build_attached_hand(
        right_world,
        right_usable,
        pose_world,
        pose_usable,
        POSE_RIGHT_WRIST
    )

    left_error = (
        calculate_attachment_error(
            left_attached,
            left_usable,
            pose_world,
            pose_usable,
            "left"
        )
    )

    right_error = (
        calculate_attachment_error(
            right_attached,
            right_usable,
            pose_world,
            pose_usable,
            "right"
        )
    )

    print()
    print("==============================")
    print("Wrist-Anchored Hand Alignment")
    print("==============================")
    print("Input:", input_path)
    print("Frames:", len(pose_world))

    print_error_stats(
        "LEFT HAND",
        left_error
    )

    print_error_stats(
        "RIGHT HAND",
        right_error
    )

    if output_path is None:

        output_dir = (
            Path(
                "data/processed/"
                "aligned_hands"
            )
            / gloss
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        video_name = (
            input_path.stem
            .replace(
                "_cleaned",
                ""
            )
        )

        output_path = (
            output_dir
            / f"{video_name}"
              "_wrist_aligned.npz"
        )

    else:

        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    # Preserve everything from
    # the cleaned file.
    output = {
        key: data[key]
        for key in data.files
    }

    # Add new representations.

    output[
        "left_hand_wrist_local"
    ] = left_local

    output[
        "right_hand_wrist_local"
    ] = right_local

    output[
        "left_hand_attached_candidate"
    ] = left_attached

    output[
        "right_hand_attached_candidate"
    ] = right_attached

    output[
        "left_attachment_error_m"
    ] = left_error

    output[
        "right_attachment_error_m"
    ] = right_error

    output[
        "hand_alignment_method"
    ] = np.array(
        "wrist_translation_candidate"
    )

    np.savez_compressed(
        output_path,
        **output
    )

    print()
    print("Saved:")
    print(output_path)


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

    process_file(
        args.input,
        args.output
    )