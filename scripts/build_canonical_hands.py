from pathlib import Path
import argparse
import numpy as np


WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17


def normalize(v):
    norm = np.linalg.norm(v)

    if norm < 1e-8:
        return None

    return v / norm


def canonicalize_hand(hand_xyz):
    """
    hand_xyz: (21, 3)

    Returns:
        canonical: (21, 3)
        rotation:  (3, 3)
        palm_scale: float
    """

    if np.isnan(hand_xyz).any():
        return None, None, None

    wrist = hand_xyz[WRIST]

    centered = (
        hand_xyz - wrist
    )

    index_mcp = centered[INDEX_MCP]
    middle_mcp = centered[MIDDLE_MCP]
    pinky_mcp = centered[PINKY_MCP]

    # --------------------------------
    # Construct palm coordinate frame
    # --------------------------------

    # Across the palm:
    # pinky side -> index side
    x_axis = normalize(
        index_mcp - pinky_mcp
    )

    # Wrist -> middle finger base
    y_temp = normalize(
        middle_mcp
    )

    if (
        x_axis is None
        or y_temp is None
    ):
        return None, None, None

    # Palm normal
    z_axis = normalize(
        np.cross(
            x_axis,
            y_temp
        )
    )

    if z_axis is None:
        return None, None, None

    # Recompute Y so axes are orthogonal
    y_axis = normalize(
        np.cross(
            z_axis,
            x_axis
        )
    )

    if y_axis is None:
        return None, None, None

    # Columns form the palm basis
    rotation = np.stack(
        [
            x_axis,
            y_axis,
            z_axis
        ],
        axis=1
    )

    # --------------------------------
    # Robust hand-size normalization
    # --------------------------------

    wrist_to_middle = np.linalg.norm(
        middle_mcp
    )

    palm_width = np.linalg.norm(
        index_mcp - pinky_mcp
    )

    palm_scale = (
        wrist_to_middle
        + palm_width
    ) / 2.0

    if palm_scale < 1e-8:
        return None, None, None

    # World/camera coordinates
    # -> palm-local coordinates
    canonical = (
        centered
        @ rotation
    )

    canonical = (
        canonical
        / palm_scale
    )

    return (
        canonical.astype(np.float32),
        rotation.astype(np.float32),
        float(palm_scale)
    )


def process_hand(
    hand_world,
    usable
):
    frames = len(hand_world)

    canonical = np.full(
        (frames, 21, 3),
        np.nan,
        dtype=np.float32
    )

    rotations = np.full(
        (frames, 3, 3),
        np.nan,
        dtype=np.float32
    )

    scales = np.full(
        frames,
        np.nan,
        dtype=np.float32
    )

    canonical_valid = np.zeros(
        frames,
        dtype=bool
    )

    for frame in range(frames):

        if not usable[frame]:
            continue

        xyz = hand_world[
            frame,
            :,
            :3
        ]

        (
            local,
            rotation,
            scale
        ) = canonicalize_hand(
            xyz
        )

        if local is None:
            continue

        canonical[frame] = local
        rotations[frame] = rotation
        scales[frame] = scale

        canonical_valid[frame] = True

    return (
        canonical,
        rotations,
        scales,
        canonical_valid
    )


def print_stats(
    name,
    scales,
    valid
):

    values = scales[
        valid
    ]

    print()
    print(name)

    print(
        "  Valid frames:",
        len(values)
    )

    if len(values) == 0:
        return

    print(
        "  Median palm scale:",
        f"{np.median(values) * 100:.2f} cm"
    )

    print(
        "  Mean palm scale:",
        f"{np.mean(values) * 100:.2f} cm"
    )

    print(
        "  Min:",
        f"{np.min(values) * 100:.2f} cm"
    )

    print(
        "  Max:",
        f"{np.max(values) * 100:.2f} cm"
    )


def main(input_path):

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
        left_canonical,
        left_rotation,
        left_scale,
        left_valid
    ) = process_hand(
        data["left_hand_world"],
        left_usable
    )

    (
        right_canonical,
        right_rotation,
        right_scale,
        right_valid
    ) = process_hand(
        data["right_hand_world"],
        right_usable
    )

    print()
    print("==============================")
    print("Canonical Hand Construction")
    print("==============================")
    print("Input:", input_path)

    print_stats(
        "LEFT HAND",
        left_scale,
        left_valid
    )

    print_stats(
        "RIGHT HAND",
        right_scale,
        right_valid
    )

    gloss = str(
        data["gloss"]
    )

    output_dir = (
        Path("data/processed/canonical_hands")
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

    output_file = (
        output_dir
        / f"{video_name}_canonical_hands.npz"
    )

    np.savez_compressed(

        output_file,

        left_hand_canonical=
            left_canonical,

        right_hand_canonical=
            right_canonical,

        left_palm_rotation=
            left_rotation,

        right_palm_rotation=
            right_rotation,

        left_palm_scale_m=
            left_scale,

        right_palm_scale_m=
            right_scale,

        left_canonical_valid=
            left_valid,

        right_canonical_valid=
            right_valid,

        timestamps_ms=
            data["timestamps_ms"]
    )

    print()
    print("Saved:")
    print(output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    main(
        args.input
    )