"""MediaPipe Tasks VIDEO mode. No legacy mp.solutions interfaces are used."""

from contextlib import ExitStack
import math

import cv2
import mediapipe as mp
import numpy as np

from .config import PipelineConfig

# Counts for the pinned Pose Full, Hand Full, and Face task bundles, per model cards.
POSE_POINTS = 33
HAND_POINTS = 21
FACE_POINTS = 478


def _landmarks(points, count):
    xyz = np.full((count, 3), np.nan, dtype=np.float32)
    valid = np.zeros(count, dtype=bool)
    visibility = np.full(count, np.nan, dtype=np.float32)
    presence = np.full(count, np.nan, dtype=np.float32)
    if not points:
        return xyz, valid, visibility, presence
    if len(points) != count:
        raise ValueError(f"MediaPipe returned {len(points)} landmarks; expected {count} for this model")
    for i, point in enumerate(points):
        values = (point.x, point.y, point.z)
        if all(value is not None and math.isfinite(value) for value in values):
            xyz[i] = values
            valid[i] = True
        for field, dest in (("visibility", visibility), ("presence", presence)):
            value = getattr(point, field, None)
            if value is not None and math.isfinite(value):
                dest[i] = value
    return xyz, valid, visibility, presence


def empty_frame(face: bool = False) -> dict:
    data = {}
    for key, count in (("pose", POSE_POINTS), ("left_hand", HAND_POINTS), ("right_hand", HAND_POINTS)):
        data[f"{key}_image_xyz"] = np.full((count, 3), np.nan, np.float32)
        data[f"{key}_world_xyz"] = np.full((count, 3), np.nan, np.float32)
        data[f"{key}_valid"] = np.zeros(count, bool)
    data["pose_visibility"] = np.full(POSE_POINTS, np.nan, np.float32)
    data["pose_presence"] = np.full(POSE_POINTS, np.nan, np.float32)
    data["left_hand_handedness_score"] = np.float32(np.nan)
    data["right_hand_handedness_score"] = np.float32(np.nan)
    data["hand_assignment_ambiguous"] = False
    if face:
        data["face_image_xyz"] = np.full((FACE_POINTS, 3), np.nan, np.float32)
        data["face_valid"] = np.zeros(FACE_POINTS, bool)
        data["face_transform_matrix"] = np.full((4, 4), np.nan, np.float32)
        data["face_blendshapes"] = {}
    return data


class LandmarkExtractor:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.stack = ExitStack()
        self.last_milliseconds = -1

    def __enter__(self):
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        video = vision.RunningMode.VIDEO
        try:
            self.pose = self.stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(base_options=base(model_asset_path=str(self.config.pose_model)),
                    running_mode=video, num_poses=1)))
            self.hands = self.stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(base_options=base(model_asset_path=str(self.config.hand_model)),
                    running_mode=video, num_hands=2)))
            self.face = None
            if self.config.face:
                self.face = self.stack.enter_context(vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(base_options=base(model_asset_path=str(self.config.face_model)),
                        running_mode=video, num_faces=1,
                        output_face_blendshapes=self.config.blendshapes,
                        output_facial_transformation_matrixes=True)))
            return self
        except Exception:
            self.stack.close()
            raise

    def __exit__(self, *_):
        self.stack.close()

    def extract(self, bgr: np.ndarray, timestamp: float) -> dict:
        # Tasks VIDEO mode needs strictly increasing integer milliseconds. The exact
        # decoded presentation timestamp remains separate in the output dataset.
        milliseconds = max(round(timestamp * 1000), self.last_milliseconds + 1)
        self.last_milliseconds = milliseconds
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        pose = self.pose.detect_for_video(image, milliseconds)
        hands = self.hands.detect_for_video(image, milliseconds)
        face = self.face.detect_for_video(image, milliseconds) if self.face else None
        data = empty_frame(self.config.face)
        if pose.pose_landmarks:
            image_xyz, valid, visibility, presence = _landmarks(pose.pose_landmarks[0], POSE_POINTS)
            data.update(pose_image_xyz=image_xyz, pose_valid=valid,
                        pose_visibility=visibility, pose_presence=presence)
            data["pose_world_xyz"] = _landmarks(pose.pose_world_landmarks[0] if pose.pose_world_landmarks else [], POSE_POINTS)[0]
        assigned = {}
        for i, categories in enumerate(hands.handedness):
            if not categories:
                continue
            label = categories[0].category_name.lower()
            score = float(categories[0].score)
            if label not in {"left", "right"} or score < self.config.min_handedness:
                data["hand_assignment_ambiguous"] = True
                continue
            if label in assigned:
                data["hand_assignment_ambiguous"] = True
                if assigned[label][1] >= score:
                    continue
            assigned[label] = (i, score)
        for label, (index, score) in assigned.items():
            key = f"{label}_hand"
            points = hands.hand_landmarks[index] if index < len(hands.hand_landmarks) else []
            world = hands.hand_world_landmarks[index] if index < len(hands.hand_world_landmarks) else []
            data[f"{key}_image_xyz"], data[f"{key}_valid"], _, _ = _landmarks(points, HAND_POINTS)
            data[f"{key}_world_xyz"] = _landmarks(world, HAND_POINTS)[0]
            data[f"{key}_handedness_score"] = np.float32(score)
        if face and face.face_landmarks:
            data["face_image_xyz"], data["face_valid"], _, _ = _landmarks(face.face_landmarks[0], FACE_POINTS)
            if face.facial_transformation_matrixes:
                data["face_transform_matrix"] = np.asarray(face.facial_transformation_matrixes[0], dtype=np.float32)
            if self.config.blendshapes and face.face_blendshapes:
                data["face_blendshapes"] = {item.category_name: float(item.score) for item in face.face_blendshapes[0]}
        return data
