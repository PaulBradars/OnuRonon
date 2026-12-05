#!/usr/bin/env python3
"""Pose-guided face-crop experiment, with crop provenance and no source edits."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def face_roi(pose, width, height, ear_width_factor=2.5, minimum_frame_fraction=0.12):
    ears = pose[[7, 8], :2] * [width, height]
    nose = pose[0, :2] * [width, height]
    if not (np.isfinite(ears).all() and np.isfinite(nose).all()):
        return None
    ear_width = abs(ears[0, 0] - ears[1, 0])
    size = max(ear_width_factor * ear_width, minimum_frame_fraction * min(width, height))
    center_x = float(np.mean(ears[:, 0]))
    x0 = max(0, round(center_x - size / 2))
    x1 = min(width, round(center_x + size / 2))
    y0 = max(0, round(nose[1] - 0.45 * size))
    y1 = min(height, round(nose[1] + 0.55 * size))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    return (x0, y0, x1, y1)


def process(path, output, model_path, crop_size, settings=None):
    settings = settings or {"ear_width_factor": 2.5, "minimum_frame_fraction": 0.12}
    with np.load(path, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    if output.exists():
        with np.load(output, allow_pickle=False) as stored:
            if (not np.array_equal(stored["timestamps_ms"], data["timestamps_ms"])
                    or str(stored["source_video"]) != str(data["source_video"])
                    or int(stored["crop_size_px"]) != crop_size
                    or str(stored["pipeline_version"]) != "2.0_face_roi_experiment"):
                raise ValueError(f"Existing face output differs from input or settings: {output}")
            return {"gloss": path.parent.name, "video": path.stem.removesuffix("_landmarks"),
                    "frames": len(stored["timestamps_ms"]),
                    "face_detection_rate": float(np.mean(stored["face_detected"])),
                    "crop_reused_frames": int(stored["face_crop_reused"].sum()),
                    "blendshape_count": len(stored["face_blendshape_names"]),
                    "status": "existing_verified"}
    cap = cv2.VideoCapture(str(data["source_video"]))
    if not cap.isOpened():
        raise FileNotFoundError(str(data["source_video"]))
    frame_count = len(data["timestamps_ms"])
    width, height = int(data["width"]), int(data["height"])
    points = np.full((frame_count, 478, 3), np.nan, np.float32)
    image_xy = np.full((frame_count, 478, 2), np.nan, np.float32)
    matrices = np.full((frame_count, 4, 4), np.nan, np.float32)
    boxes = np.full((frame_count, 4), -1, np.int32)
    detected = np.zeros(frame_count, bool)
    crop_from_previous = np.zeros(frame_count, bool)
    scores = []
    names = None
    last_box = None
    last_box_frame = -100
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            for t in range(frame_count):
                okay, frame = cap.read()
                if not okay:
                    raise ValueError(f"Video ended at frame {t}")
                box = face_roi(data["pose_normalized"][t], width, height,
                               settings["ear_width_factor"], settings["minimum_frame_fraction"])
                if box is None and last_box is not None and t - last_box_frame <= 2:
                    box = last_box
                    crop_from_previous[t] = True
                if box is None:
                    scores.append(None)
                    continue
                last_box, last_box_frame = box, t
                x0, y0, x1, y1 = box
                boxes[t] = box
                crop = cv2.resize(frame[y0:y1, x0:x1], (crop_size, crop_size))
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                result = detector.detect_for_video(image, int(data["timestamps_ms"][t]))
                if not result.face_landmarks:
                    scores.append(None)
                    continue
                landmarks = result.face_landmarks[0]
                if len(landmarks) != 478:
                    raise ValueError(f"Unexpected face point count: {len(landmarks)}")
                frame_xyz = np.array([[p.x, p.y, p.z] for p in landmarks], np.float32)
                points[t] = frame_xyz
                image_xy[t, :, 0] = (x0 + frame_xyz[:, 0] * (x1 - x0)) / width
                image_xy[t, :, 1] = (y0 + frame_xyz[:, 1] * (y1 - y0)) / height
                detected[t] = True
                if result.facial_transformation_matrixes:
                    matrices[t] = np.asarray(result.facial_transformation_matrixes[0], np.float32)
                blendshapes = {item.category_name: float(item.score) for item in result.face_blendshapes[0]} if result.face_blendshapes else {}
                if names is None:
                    names = sorted(blendshapes)
                scores.append(blendshapes)
    finally:
        cap.release()
    names = names or []
    blend = np.full((frame_count, len(names)), np.nan, np.float32)
    for t, values in enumerate(scores):
        if values:
            blend[t] = [values.get(name, np.nan) for name in names]
    result = {"timestamps_ms": data["timestamps_ms"], "face_crop_xyz": points,
              "face_image_xy": image_xy, "face_transform_crop_camera": matrices,
              "face_blendshape_names": np.array(names, dtype="U64"), "face_blendshape_scores": blend,
              "face_detected": detected, "face_crop_box_px": boxes,
              "face_crop_reused": crop_from_previous, "crop_size_px": np.int32(crop_size),
              "source_video": data["source_video"], "pipeline_version": np.array("2.0_face_roi_experiment")}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    status = "created"
    return {"gloss": path.parent.name, "video": path.stem.removesuffix("_landmarks"),
            "frames": frame_count, "face_detection_rate": float(np.mean(detected)),
            "crop_reused_frames": int(crop_from_previous.sum()), "blendshape_count": len(names), "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data/landmarks_v2_corrected"))
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/face_roi_v2"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/face_roi_v2"))
    parser.add_argument("--model", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--crop-size", type=int)
    parser.add_argument("--config", type=Path, default=Path("configs/reconstruction_v2.json"))
    parser.add_argument("--video", default="video01")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))["face_crop"]
    crop_size = args.crop_size or settings["crop_size_px"]
    files = sorted(args.input_root.glob(f"*/{args.video}_landmarks.npz"))
    rows = []
    for path in files:
        output = args.output_root / path.parent.name / f"{args.video}_face_roi_v2.npz"
        try:
            row = process(path, output, args.model, crop_size, settings)
            row["error"] = ""
            print(row["status"].upper(), path, "face rate", round(row["face_detection_rate"], 3))
        except (OSError, ValueError, KeyError) as exc:
            row = {"gloss": path.parent.name, "video": args.video, "error": str(exc)}
            print("ERROR", path, exc)
        rows.append(row)
    args.report_root.mkdir(parents=True, exist_ok=True)
    (args.report_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
