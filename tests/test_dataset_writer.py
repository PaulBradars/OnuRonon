import json

import numpy as np
import pytest

from src.dataset_writer import load_sample, save_sample, validate_arrays, validate_metadata
from src.landmark_extractor import empty_frame
from src.main import _stack


def sample_arrays():
    frames = [empty_frame(), empty_frame()]
    frames[0]["pose_image_xyz"][0] = [0.1, 0.2, 0.3]
    frames[0]["pose_valid"][0] = True
    arrays = _stack(frames, [0.0, 0.1], [0, 1])
    arrays["large_motion_jump"] = np.zeros(2, bool)
    return arrays


def sample_metadata():
    return {"sample_id": "demo", "gloss_id": "HELLO", "signer_id": "unknown",
            "source_video": "demo.avi", "source_fps": 10, "processed_fps": 10,
            "frame_count": 2, "image_width": 32, "image_height": 24,
            "landmark_schema_version": "1.0", "coordinate_systems": {},
            "mediapipe_model": {}, "quality_summary": {}}


def test_shapes_missingness_and_roundtrip(tmp_path):
    arrays = sample_arrays()
    assert arrays["pose_image_xyz"].shape == (2, 33, 3)
    assert arrays["left_hand_world_xyz"].shape == (2, 21, 3)
    assert np.isnan(arrays["right_hand_image_xyz"]).all()
    assert arrays["pose_valid"].sum() == 1
    npz, metadata_path = save_sample(tmp_path, "demo", arrays, sample_metadata())
    assert np.array_equal(load_sample(npz)["pose_valid"], arrays["pose_valid"])
    assert json.loads(metadata_path.read_text())["sample_id"] == "demo"


def test_schema_rejects_inconsistent_mask_and_metadata():
    arrays = sample_arrays()
    arrays["left_hand_image_xyz"][0, 0] = 0
    with pytest.raises(ValueError, match="NaN"):
        validate_arrays(arrays)
    metadata = sample_metadata()
    metadata["landmark_schema_version"] = "2.0"
    with pytest.raises(ValueError):
        validate_metadata(metadata)
