from pathlib import Path
import argparse
import numpy as np


# MediaPipe pose indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

LEFT_ELBOW = 13
RIGHT_ELBOW = 14

LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_HIP = 23
RIGHT_HIP = 24


UPPER_BODY_INDICES = np.array([
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP
], dtype=np.int32)


UPPER_BODY_NAMES = np.array([
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip"
])


def normalize(v):
    length = np.linalg.norm(v)

    if length < 1e-8:
        return None

    return v / length


def build_body_frame(pose_xyz):
    """
    Construct a torso-local coordinate frame.

    X = left/right shoulder direction
    Y = hips -> shoulders direction
    Z = perpendicular to torso plane
    """

    left_shoulder = pose_xyz[
        LEFT_SHOULDER
    ]

    right_shoulder = pose_xyz[
        RIGHT_SHOULDER
    ]

    left_hip = pose_xyz[
        LEFT_HIP
    ]

    right_hip = pose_xyz[
        RIGHT_HIP
    ]

    shoulder_center = (
        left_shoulder
        + right_shoulder
    ) / 2.0

    hip_center = (
        left_hip
        + right_hip
    ) / 2.0

    x_axis = normalize(
        right_shoulder
        - left_shoulder
    )

    y_temp = normalize(
        shoulder_center
        - hip_center
    )

    if (
        x_axis is None
        or y_temp is None
    ):
        return None

    z_axis = normalize(
        np.cross(
            x_axis,
            y_temp
        )
    )

    if z_axis is None:
        return None

    # Recalculate Y so frame
    # becomes orthogonal
    y_axis = normalize(
        np.cross(
            z_axis,
            x_axis
        )
    )

    if y_axis is None:
        return None

    basis = np.stack(
        [
            x_axis,
            y_axis,
            z_axis
        ],
        axis=1
    )

    return (
        shoulder_center,
        hip_center,
        basis
    )


def calculate_video_body_scale(
    pose_world,
    pose_usable
):
    """
    Use median shoulder width over the whole
    video instead of changing body scale
    independently every frame.
    """

    widths = []

    for frame in range(
        len(pose_world)
    ):

        if not pose_usable[frame]:
            continue

        xyz = pose_world[
            frame,
            :,
            :3
        ]

        if np.isnan(xyz).any():
            continue

        width = np.linalg.norm(
            xyz[RIGHT_SHOULDER]
            - xyz[LEFT_SHOULDER]
        )

        if np.isfinite(width):
            widths.append(width)

    if not widths:
        raise ValueError(
            "Could not estimate body scale."
        )

    return float(
        np.median(widths)
    )


def canonicalize_pose(
    pose_world,
    pose_usable,
    body_scale
):

    frames = len(
        pose_world
    )

    canonical_pose = np.full(
        (
            frames,
            33,
            3
        ),
        np.nan,
        dtype=np.float32
    )

    torso_basis = np.full(
        (
            frames,
            3,
            3
        ),
        np.nan,
        dtype=np.float32
    )

    shoulder_centers = np.full(
        (
            frames,
            3
        ),
        np.nan,
        dtype=np.float32
    )

    hip_centers = np.full(
        (
            frames,
            3
        ),
        np.nan,
        dtype=np.float32
    )

    canonical_valid = np.zeros(
        frames,
        dtype=bool
    )

    for frame in range(
        frames
    ):

        if not pose_usable[frame]:
            continue

        xyz = pose_world[
            frame,
            :,
            :3
        ]

        if np.isnan(xyz).any():
            continue

        result = build_body_frame(
            xyz
        )

        if result is None:
            continue

        (
            shoulder_center,
            hip_center,
            basis
        ) = result

        # Origin = shoulder center
        centered = (
            xyz
            - shoulder_center
        )

        # Camera/world coordinates
        # -> body-local coordinates
        local = (
            centered
            @ basis
        )

        # Normalize by ONE fixed
        # scale for the entire video
        local = (
            local
            / body_scale
        )

        canonical_pose[
            frame
        ] = local

        torso_basis[
            frame
        ] = basis

        shoulder_centers[
            frame
        ] = shoulder_center

        hip_centers[
            frame
        ] = hip_center

        canonical_valid[
            frame
        ] = True

    return (
        canonical_pose,
        torso_basis,
        shoulder_centers,
        hip_centers,
        canonical_valid
    )


def main(
    cleaned_path,
    hands_path
):

    cleaned_path = Path(
        cleaned_path
    )

    hands_path = Path(
        hands_path
    )

    if not cleaned_path.exists():
        raise FileNotFoundError(
            cleaned_path
        )

    if not hands_path.exists():
        raise FileNotFoundError(
            hands_path
        )

    cleaned = np.load(
        cleaned_path
    )

    hands = np.load(
        hands_path
    )

    # -----------------------------
    # Verify sequence compatibility
    # -----------------------------

    timestamps = cleaned[
        "timestamps_ms"
    ]

    hand_timestamps = hands[
        "timestamps_ms"
    ]

    if len(timestamps) != len(
        hand_timestamps
    ):
        raise ValueError(
            "Pose and hand files "
            "have different frame counts."
        )

    if not np.array_equal(
        timestamps,
        hand_timestamps
    ):
        raise ValueError(
            "Pose and hand timestamps "
            "do not match."
        )

    pose_usable = (
        cleaned["pose_usable"]
        if "pose_usable"
        in cleaned.files
        else cleaned["pose_valid"]
    )

    # -----------------------------
    # Fixed per-video body scale
    # -----------------------------

    body_scale = (
        calculate_video_body_scale(
            cleaned["pose_world"],
            pose_usable
        )
    )

    (
        canonical_pose,
        torso_basis,
        shoulder_center_world,
        hip_center_world,
        canonical_pose_valid
    ) = canonicalize_pose(

        cleaned["pose_world"],

        pose_usable,

        body_scale
    )

    upper_body = (
        canonical_pose[
            :,
            UPPER_BODY_INDICES,
            :
        ]
    )

    # Wrist anchors in body space
    left_wrist_body = (
        canonical_pose[
            :,
            LEFT_WRIST,
            :
        ]
    )

    right_wrist_body = (
        canonical_pose[
            :,
            RIGHT_WRIST,
            :
        ]
    )

    print()
    print("==============================")
    print("Canonical Motion Construction")
    print("==============================")

    print(
        "Cleaned motion:",
        cleaned_path
    )

    print(
        "Canonical hands:",
        hands_path
    )

    print(
        "Frames:",
        len(timestamps)
    )

    print(
        "Body scale "
        "(median shoulder width):",
        f"{body_scale * 100:.2f} cm"
    )

    print(
        "Canonical pose valid:",
        int(
            np.sum(
                canonical_pose_valid
            )
        ),
        "/",
        len(timestamps)
    )

    print(
        "Left canonical hand valid:",
        int(
            np.sum(
                hands[
                    "left_canonical_valid"
                ]
            )
        ),
        "/",
        len(timestamps)
    )

    print(
        "Right canonical hand valid:",
        int(
            np.sum(
                hands[
                    "right_canonical_valid"
                ]
            )
        ),
        "/",
        len(timestamps)
    )

    gloss = str(
        cleaned["gloss"]
    )

    video_name = (
        cleaned_path.stem
        .replace(
            "_cleaned",
            ""
        )
    )

    output_dir = (
        Path(
            "data/processed/"
            "canonical_motion"
        )
        / gloss
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / f"{video_name}"
          "_canonical_motion.npz"
    )

    np.savez_compressed(

        output_file,

        gloss=
            cleaned["gloss"],

        source_video=
            cleaned["source_video"],

        timestamps_ms=
            timestamps,

        # ------------------
        # BODY
        # ------------------

        pose_body_canonical=
            canonical_pose,

        upper_body_canonical=
            upper_body,

        upper_body_indices=
            UPPER_BODY_INDICES,

        upper_body_names=
            UPPER_BODY_NAMES,

        torso_basis_world=
            torso_basis,

        shoulder_center_world=
            shoulder_center_world,

        hip_center_world=
            hip_center_world,

        body_scale_m=
            np.float32(
                body_scale
            ),

        pose_canonical_valid=
            canonical_pose_valid,

        # ------------------
        # WRIST ANCHORS
        # ------------------

        left_wrist_body=
            left_wrist_body,

        right_wrist_body=
            right_wrist_body,

        # ------------------
        # HAND SHAPE
        # ------------------

        left_hand_canonical=
            hands[
                "left_hand_canonical"
            ],

        right_hand_canonical=
            hands[
                "right_hand_canonical"
            ],

        left_palm_rotation=
            hands[
                "left_palm_rotation"
            ],

        right_palm_rotation=
            hands[
                "right_palm_rotation"
            ],

        left_palm_scale_m=
            hands[
                "left_palm_scale_m"
            ],

        right_palm_scale_m=
            hands[
                "right_palm_scale_m"
            ],

        left_hand_valid=
            hands[
                "left_canonical_valid"
            ],

        right_hand_valid=
            hands[
                "right_canonical_valid"
            ]
    )

    print()
    print("Saved:")
    print(output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cleaned",
        required=True
    )

    parser.add_argument(
        "--hands",
        required=True
    )

    args = parser.parse_args()

    main(
        args.cleaned,
        args.hands
    )