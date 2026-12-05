from pathlib import Path
import argparse
import numpy as np


# Hand landmarks
HAND_WRIST = 0
HAND_THUMB = 4
HAND_INDEX = 8
HAND_PINKY = 20

# Pose landmarks
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16

POSE_LEFT_PINKY = 17
POSE_RIGHT_PINKY = 18

POSE_LEFT_INDEX = 19
POSE_RIGHT_INDEX = 20

POSE_LEFT_THUMB = 21
POSE_RIGHT_THUMB = 22


def get_correspondences(side):

    if side == "left":
        return [
            (HAND_WRIST, POSE_LEFT_WRIST),
            (HAND_THUMB, POSE_LEFT_THUMB),
            (HAND_INDEX, POSE_LEFT_INDEX),
            (HAND_PINKY, POSE_LEFT_PINKY),
        ]

    return [
        (HAND_WRIST, POSE_RIGHT_WRIST),
        (HAND_THUMB, POSE_RIGHT_THUMB),
        (HAND_INDEX, POSE_RIGHT_INDEX),
        (HAND_PINKY, POSE_RIGHT_PINKY),
    ]


def rigid_fit(source, target):
    """
    Kabsch rigid alignment.

    source: N x 3
    target: N x 3

    Returns:
        R
        translation
        transformed_source
    """

    source_center = np.mean(
        source,
        axis=0
    )

    target_center = np.mean(
        target,
        axis=0
    )

    X = source - source_center
    Y = target - target_center

    H = X.T @ Y

    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Prevent reflection
    if np.linalg.det(R) < 0:

        Vt[-1, :] *= -1

        R = Vt.T @ U.T

    transformed = (
        X @ R.T
        + target_center
    )

    translation = (
        target_center
        - source_center @ R.T
    )

    return (
        R,
        translation,
        transformed
    )


def similarity_fit(source, target):
    """
    Rotation + translation + uniform scale.

    Used only as a diagnostic for now.
    """

    source_center = np.mean(
        source,
        axis=0
    )

    target_center = np.mean(
        target,
        axis=0
    )

    X = source - source_center
    Y = target - target_center

    H = X.T @ Y

    U, S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:

        Vt[-1, :] *= -1

        R = Vt.T @ U.T

    rotated = X @ R.T

    denominator = np.sum(
        rotated ** 2
    )

    if denominator < 1e-12:
        return None

    scale = (
        np.sum(rotated * Y)
        / denominator
    )

    transformed = (
        scale * rotated
        + target_center
    )

    translation = (
        target_center
        - scale
        * (source_center @ R.T)
    )

    return (
        R,
        scale,
        translation,
        transformed
    )


def mean_error(a, b):

    distances = np.linalg.norm(
        a - b,
        axis=1
    )

    return float(
        np.mean(distances)
    )


def analyze_hand(
    hand_world,
    hand_usable,
    pose_world,
    pose_usable,
    side
):

    pairs = get_correspondences(
        side
    )

    frames = len(hand_world)

    translation_errors = []
    rigid_errors = []
    similarity_errors = []
    scales = []

    rigid_all = np.full(
        (frames, 21, 3),
        np.nan,
        dtype=np.float32
    )

    similarity_all = np.full(
        (frames, 21, 3),
        np.nan,
        dtype=np.float32
    )

    for frame in range(frames):

        if not (
            hand_usable[frame]
            and pose_usable[frame]
        ):
            continue

        hand_xyz = hand_world[
            frame, :, :3
        ]

        pose_xyz = pose_world[
            frame, :, :3
        ]

        if (
            np.isnan(hand_xyz).any()
            or np.isnan(pose_xyz).any()
        ):
            continue

        source = np.array([
            hand_xyz[h]
            for h, p in pairs
        ])

        target = np.array([
            pose_xyz[p]
            for h, p in pairs
        ])

        # ------------------------
        # Translation-only baseline
        # ------------------------

        hand_wrist = source[0]
        pose_wrist = target[0]

        translated = (
            source
            - hand_wrist
            + pose_wrist
        )

        translation_errors.append(
            mean_error(
                translated,
                target
            )
        )

        # ------------------------
        # Rigid alignment
        # ------------------------

        (
            R,
            t,
            rigid_source
        ) = rigid_fit(
            source,
            target
        )

        rigid_errors.append(
            mean_error(
                rigid_source,
                target
            )
        )

        rigid_all[frame] = (
            hand_xyz @ R.T
            + t
        )

        # ------------------------
        # Similarity alignment
        # ------------------------

        result = similarity_fit(
            source,
            target
        )

        if result is None:
            continue

        (
            R2,
            scale,
            t2,
            similarity_source
        ) = result

        similarity_errors.append(
            mean_error(
                similarity_source,
                target
            )
        )

        scales.append(
            scale
        )

        similarity_all[frame] = (
            scale
            * (hand_xyz @ R2.T)
            + t2
        )

    return {
        "translation_errors":
            np.array(
                translation_errors
            ),

        "rigid_errors":
            np.array(
                rigid_errors
            ),

        "similarity_errors":
            np.array(
                similarity_errors
            ),

        "scales":
            np.array(scales),

        "rigid_candidate":
            rigid_all,

        "similarity_candidate":
            similarity_all,
    }


def print_statistics(
    side,
    result
):

    print()
    print(
        f"{side.upper()} HAND"
    )

    for name, key in [
        (
            "Translation only",
            "translation_errors"
        ),
        (
            "Rigid",
            "rigid_errors"
        ),
        (
            "Similarity",
            "similarity_errors"
        ),
    ]:

        values = result[key]

        if len(values) == 0:
            continue

        print()
        print(name)

        print(
            "  Median:",
            f"{np.median(values) * 100:.2f} cm"
        )

        print(
            "  Mean:",
            f"{np.mean(values) * 100:.2f} cm"
        )

        print(
            "  90th percentile:",
            f"{np.percentile(values, 90) * 100:.2f} cm"
        )

    scales = result[
        "scales"
    ]

    if len(scales) > 0:

        print()
        print("Estimated scale")

        print(
            "  Median:",
            f"{np.median(scales):.3f}"
        )

        print(
            "  Mean:",
            f"{np.mean(scales):.3f}"
        )

        print(
            "  Min:",
            f"{np.min(scales):.3f}"
        )

        print(
            "  Max:",
            f"{np.max(scales):.3f}"
        )


def main(input_path):

    input_path = Path(
        input_path
    )

    data = np.load(
        input_path
    )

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

    left = analyze_hand(
        data["left_hand_world"],
        left_usable,
        data["pose_world"],
        pose_usable,
        "left"
    )

    right = analyze_hand(
        data["right_hand_world"],
        right_usable,
        data["pose_world"],
        pose_usable,
        "right"
    )

    print()
    print(
        "=============================="
    )
    print(
        "3D Hand Alignment Diagnosis"
    )
    print(
        "=============================="
    )
    print(
        "Input:",
        input_path
    )

    print_statistics(
        "left",
        left
    )

    print_statistics(
        "right",
        right
    )

    output_dir = Path(
        "data/processed/"
        "alignment_diagnostics/"
        "LOVE"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / "video01_alignment_test.npz"
    )

    np.savez_compressed(

        output_file,

        left_rigid_candidate=
            left["rigid_candidate"],

        right_rigid_candidate=
            right["rigid_candidate"],

        left_similarity_candidate=
            left["similarity_candidate"],

        right_similarity_candidate=
            right["similarity_candidate"],

        left_scales=
            left["scales"],

        right_scales=
            right["scales"],

        left_rigid_errors=
            left["rigid_errors"],

        right_rigid_errors=
            right["rigid_errors"],

        left_similarity_errors=
            left["similarity_errors"],

        right_similarity_errors=
            right["similarity_errors"],
    )

    print()
    print(
        "Diagnostic saved:"
    )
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