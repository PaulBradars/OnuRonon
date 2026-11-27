"""Schema-checked landmark NPZ and JSON metadata."""

import json
import math
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

SCHEMA_VERSION = "1.0"
POINTS = {"pose": 33, "left_hand": 21, "right_hand": 21, "face": 478}


def validate_arrays(arrays: dict) -> None:
    if "timestamps" not in arrays:
        raise ValueError("Missing timestamps")
    times = arrays["timestamps"]
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be nonempty, finite, and strictly increasing")
    count = len(times)
    for part in ("pose", "left_hand", "right_hand") + (("face",) if "face_valid" in arrays else ()):
        mask = arrays[f"{part}_valid"]
        if mask.shape != (count, POINTS[part]) or mask.dtype != bool:
            raise ValueError(f"Invalid {part} mask")
        for suffix in (("image_xyz", "world_xyz") if part != "face" else ("image_xyz",)):
            key = f"{part}_{suffix}"
            xyz = arrays[key]
            if xyz.shape != (count, POINTS[part], 3):
                raise ValueError(f"Invalid {key} shape")
            if np.any(np.isfinite(xyz[~mask])):
                raise ValueError(f"Missing {part} positions must be NaN")
            if suffix == "image_xyz" and np.any(~np.isfinite(xyz[mask])):
                raise ValueError(f"Valid {part} image positions must be finite")
    if arrays["pose_visibility"].shape != (count, POINTS["pose"]):
        raise ValueError("Invalid pose visibility shape")
    if arrays["pose_presence"].shape != (count, POINTS["pose"]):
        raise ValueError("Invalid pose presence shape")
    if arrays["source_frame_indices"].shape != (count,) or np.any(np.diff(arrays["source_frame_indices"]) <= 0):
        raise ValueError("Invalid source frame indices")
    for part in ("pose", "left_hand", "right_hand") + (("face",) if "face_valid" in arrays else ()):
        detected = arrays[f"{part}_detected"]
        if detected.shape != (count,) or detected.dtype != bool or not np.array_equal(detected, arrays[f"{part}_valid"].any(axis=1)):
            raise ValueError(f"Invalid {part} detection flags")
    if arrays["missing_landmark_count"].shape != (count,) or arrays["large_motion_jump"].shape != (count,):
        raise ValueError("Invalid quality arrays")
    if "face_valid" in arrays and arrays["face_transform_matrix"].shape != (count, 4, 4):
        raise ValueError("Invalid face transform shape")


def validate_metadata(data: dict) -> None:
    required = {"sample_id", "gloss_id", "signer_id", "source_video", "source_fps",
                "processed_fps", "frame_count", "image_width", "image_height",
                "landmark_schema_version", "coordinate_systems", "mediapipe_model", "quality_summary"}
    if not required <= data.keys() or data["landmark_schema_version"] != SCHEMA_VERSION:
        raise ValueError("Invalid landmark metadata schema")
    if any(not isinstance(data[key], str) or not data[key] for key in ("sample_id", "gloss_id", "signer_id", "source_video")):
        raise ValueError("Invalid sample, label, or source string")
    if any(not isinstance(data[key], int) or data[key] <= 0 for key in ("frame_count", "image_width", "image_height")):
        raise ValueError("Invalid sample ID or video dimensions")
    if not isinstance(data["processed_fps"], (int, float)) or not math.isfinite(data["processed_fps"]) or data["processed_fps"] <= 0:
        raise ValueError("Invalid processed FPS")
    if data["source_fps"] is not None and (not isinstance(data["source_fps"], (int, float)) or not math.isfinite(data["source_fps"]) or data["source_fps"] <= 0):
        raise ValueError("Invalid source FPS")
    if any(not isinstance(data[key], dict) for key in ("coordinate_systems", "mediapipe_model", "quality_summary")):
        raise ValueError("Invalid metadata objects")


def save_sample(output: Path, sample_id: str, arrays: dict, metadata: dict) -> tuple[Path, Path]:
    validate_arrays(arrays)
    validate_metadata(metadata)
    if metadata["frame_count"] != len(arrays["timestamps"]) or metadata["sample_id"] != sample_id:
        raise ValueError("Metadata and arrays disagree")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    npz = output / f"{sample_id}.npz"
    js = output / f"{sample_id}.json"
    if npz.exists() or js.exists():
        raise FileExistsError(f"Output already exists for {sample_id}")
    temp_npz = output / f".{sample_id}.{uuid4().hex}.npz"
    temp_json = output / f".{sample_id}.{uuid4().hex}.json"
    try:
        np.savez_compressed(temp_npz, **arrays)
        temp_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_npz, npz)
        os.replace(temp_json, js)
    except Exception:
        temp_npz.unlink(missing_ok=True)
        temp_json.unlink(missing_ok=True)
        npz.unlink(missing_ok=True)
        raise
    return npz, js


def load_sample(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    validate_arrays(arrays)
    return arrays
