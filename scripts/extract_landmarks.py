from pathlib import Path
import argparse

import cv2
import mediapipe as mp
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

UPPER_BODY_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24)
]


def landmarks_to_array(landmarks, count):
    arr = np.full((count, 5), np.nan, dtype=np.float32)

    if not landmarks:
        return arr

    for i, lm in enumerate(landmarks[:count]):
        arr[i, 0] = lm.x
        arr[i, 1] = lm.y
        arr[i, 2] = lm.z

        visibility = getattr(lm, "visibility", None)
        presence = getattr(lm, "presence", None)

        if visibility is not None:
            arr[i, 3] = visibility

        if presence is not None:
            arr[i, 4] = presence

    return arr


def to_pixel(lm, width, height):
    x = int(lm.x * width)
    y = int(lm.y * height)

    if 0 <= x < width and 0 <= y < height:
        return x, y

    return None


def draw_landmarks(frame, landmarks, connections, color):
    if not landmarks:
        return

    height, width = frame.shape[:2]

    for a, b in connections:
        if a >= len(landmarks) or b >= len(landmarks):
            continue

        p1 = to_pixel(landmarks[a], width, height)
        p2 = to_pixel(landmarks[b], width, height)

        if p1 is not None and p2 is not None:
            cv2.line(frame, p1, p2, color, 2)

    for lm in landmarks:
        p = to_pixel(lm, width, height)

        if p is not None:
            cv2.circle(frame, p, 3, color, -1)


def separate_hands(hand_result):
    """
    Convert MediaPipe's detected-hand list into:
        left landmarks
        left world landmarks
        right landmarks
        right world landmarks
    """

    left = None
    left_world = None

    right = None
    right_world = None

    for i, handedness_list in enumerate(hand_result.handedness):

        if not handedness_list:
            continue

        label = handedness_list[0].category_name

        landmarks = hand_result.hand_landmarks[i]
        world = hand_result.hand_world_landmarks[i]

        if label == "Left":
            left = landmarks
            left_world = world

        elif label == "Right":
            right = landmarks
            right_world = world

    return left, left_world, right, right_world


def process_video(
    video_path,
    pose_model,
    hand_model,
    landmark_root=Path("data/landmarks"),
    overlay_root=Path("data/processed/overlays"),
    write_overlay=True,
):

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not Path(pose_model).exists():
        raise FileNotFoundError(
            f"Pose model not found: {pose_model}"
        )

    if not Path(hand_model).exists():
        raise FileNotFoundError(
            f"Hand model not found: {hand_model}"
        )

    gloss = video_path.parent.name
    video_name = video_path.stem

    landmark_dir = Path(landmark_root) / gloss
    overlay_dir = Path(overlay_root) / gloss

    landmark_dir.mkdir(parents=True, exist_ok=True)
    if write_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    landmark_output = (
        landmark_dir /
        f"{video_name}_landmarks.npz"
    )

    overlay_output = (
        overlay_dir /
        f"{video_name}_overlay.mp4"
    )

    if landmark_output.exists() or (write_overlay and overlay_output.exists()):
        raise FileExistsError(f"Existing extraction output for {video_path}; choose a new versioned output root")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print()
    print("Video")
    print("-----")
    print("Gloss:", gloss)
    print("File:", video_path)
    print("FPS:", fps)
    print("Frames:", total_frames)
    print("Resolution:", width, "x", height)

    writer = (cv2.VideoWriter(str(overlay_output), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height)) if write_overlay else None)

    BaseOptions = mp.tasks.BaseOptions
    RunningMode = mp.tasks.vision.RunningMode

    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseOptions = mp.tasks.vision.PoseLandmarkerOptions

    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandOptions = mp.tasks.vision.HandLandmarkerOptions

    pose_options = PoseOptions(
        base_options=BaseOptions(
            model_asset_path=str(pose_model)
        ),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    hand_options = HandOptions(
        base_options=BaseOptions(
            model_asset_path=str(hand_model)
        ),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    timestamps = []

    pose_normalized = []
    pose_world = []

    left_normalized = []
    left_world = []

    right_normalized = []
    right_world = []

    pose_valid = []
    left_valid = []
    right_valid = []

    previous_timestamp = -1
    frame_index = 0

    with (
        PoseLandmarker.create_from_options(
            pose_options
        ) as pose_landmarker,

        HandLandmarker.create_from_options(
            hand_options
        ) as hand_landmarker
    ):

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            timestamp_ms = cap.get(
                cv2.CAP_PROP_POS_MSEC
            )

            if (
                timestamp_ms < 0
                or timestamp_ms <= previous_timestamp
            ):
                timestamp_ms = (
                    frame_index * 1000.0 / fps
                )

            timestamp_ms = int(round(timestamp_ms))

            if timestamp_ms <= previous_timestamp:
                timestamp_ms = previous_timestamp + 1

            previous_timestamp = timestamp_ms

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # -------------------------
            # Pose
            # -------------------------

            pose_result = (
                pose_landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )
            )

            if pose_result.pose_landmarks:
                pose = pose_result.pose_landmarks[0]
                pose_w = (
                    pose_result
                    .pose_world_landmarks[0]
                )
            else:
                pose = None
                pose_w = None

            # -------------------------
            # Hands
            # -------------------------

            hand_result = (
                hand_landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )
            )

            (
                left,
                left_w,
                right,
                right_w
            ) = separate_hands(hand_result)

            # -------------------------
            # Save numerical data
            # -------------------------

            timestamps.append(timestamp_ms)

            pose_normalized.append(
                landmarks_to_array(pose, 33)
            )

            pose_world.append(
                landmarks_to_array(pose_w, 33)
            )

            left_normalized.append(
                landmarks_to_array(left, 21)
            )

            left_world.append(
                landmarks_to_array(left_w, 21)
            )

            right_normalized.append(
                landmarks_to_array(right, 21)
            )

            right_world.append(
                landmarks_to_array(right_w, 21)
            )

            pose_valid.append(pose is not None)
            left_valid.append(left is not None)
            right_valid.append(right is not None)

            # -------------------------
            # Overlay video
            # -------------------------

            if writer is not None:
                overlay = frame.copy()
                draw_landmarks(overlay, pose, UPPER_BODY_CONNECTIONS, (0, 255, 0))
                draw_landmarks(overlay, left, HAND_CONNECTIONS, (255, 0, 0))
                draw_landmarks(overlay, right, HAND_CONNECTIONS, (0, 0, 255))
                cv2.putText(overlay, f"{gloss} | frame {frame_index}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                writer.write(overlay)

            frame_index += 1

            if frame_index % 30 == 0:
                print(
                    f"Processed {frame_index}/"
                    f"{total_frames}"
                )

    cap.release()
    if writer is not None:
        writer.release()

    timestamps = np.asarray(
        timestamps,
        dtype=np.int64
    )

    pose_normalized = np.asarray(
        pose_normalized,
        dtype=np.float32
    )

    pose_world = np.asarray(
        pose_world,
        dtype=np.float32
    )

    left_normalized = np.asarray(
        left_normalized,
        dtype=np.float32
    )

    left_world = np.asarray(
        left_world,
        dtype=np.float32
    )

    right_normalized = np.asarray(
        right_normalized,
        dtype=np.float32
    )

    right_world = np.asarray(
        right_world,
        dtype=np.float32
    )

    pose_valid = np.asarray(
        pose_valid,
        dtype=bool
    )

    left_valid = np.asarray(
        left_valid,
        dtype=bool
    )

    right_valid = np.asarray(
        right_valid,
        dtype=bool
    )

    np.savez_compressed(
        landmark_output,

        gloss=gloss,
        source_video=str(video_path),

        timestamps_ms=timestamps,

        pose_normalized=pose_normalized,
        pose_world=pose_world,

        left_hand_normalized=left_normalized,
        left_hand_world=left_world,

        right_hand_normalized=right_normalized,
        right_hand_world=right_world,

        pose_valid=pose_valid,
        left_hand_valid=left_valid,
        right_hand_valid=right_valid,

        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height)
    )

    print()
    print("Completed")
    print("---------")
    print("Frames:", frame_index)

    if frame_index > 0:
        print(
            f"Pose detection: "
            f"{pose_valid.mean()*100:.1f}%"
        )

        print(
            f"Left hand detection: "
            f"{left_valid.mean()*100:.1f}%"
        )

        print(
            f"Right hand detection: "
            f"{right_valid.mean()*100:.1f}%"
        )

    print()
    print("Saved landmarks:")
    print(landmark_output)

    if writer is not None:
        print()
        print("Saved overlay:")
        print(overlay_output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        required=True
    )

    parser.add_argument(
        "--pose-model",
        default="models/pose_landmarker_full.task"
    )

    parser.add_argument(
        "--hand-model",
        default="models/hand_landmarker.task"
    )
    parser.add_argument("--landmark-root", type=Path, default=Path("data/landmarks"))
    parser.add_argument("--overlay-root", type=Path, default=Path("data/processed/overlays"))
    parser.add_argument("--no-overlay", action="store_true")

    args = parser.parse_args()

    process_video(
        args.video,
        args.pose_model,
        args.hand_model,
        args.landmark_root,
        args.overlay_root,
        write_overlay=not args.no_overlay,
    )
