import csv

import numpy as np

from src.config import PipelineConfig
from src.dataset_writer import load_sample
from src.landmark_extractor import empty_frame
from src.main import discover, process_batch
from test_video_reader import make_video


class FakeExtractor:
    def __init__(self, config):
        self.config = config

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def extract(self, image, timestamp):
        result = empty_frame()
        result["pose_image_xyz"][0] = [0.5, 0.5, 0]
        result["pose_valid"][0] = True
        return result


def test_folder_batch_and_visualizations(tmp_path):
    raw = tmp_path / "raw"
    for gloss in ("SCHOOL", "HELLO"):
        directory = raw / gloss
        directory.mkdir(parents=True)
        make_video(directory / f"{gloss.lower()}.avi", frames=3)
    pose, hand = tmp_path / "pose.task", tmp_path / "hand.task"
    pose.write_bytes(b"test")
    hand.write_bytes(b"test")
    config = PipelineConfig(pose_model=pose, hand_model=hand, overlay=True,
                            landmarks_video=True, wrist_plot=True)
    samples = discover(raw)
    assert len(samples) == 2
    assert all(sample.label_source == "directory_inferred" for sample in samples)
    output = tmp_path / "processed"
    summary = process_batch(samples, output, config, FakeExtractor)
    assert summary.status.tolist() == ["ok", "ok"]
    for sample in samples:
        arrays = load_sample(output / f"{sample.sample_id}.npz")
        assert arrays["pose_image_xyz"].shape == (3, 33, 3)
        assert (output / f"{sample.sample_id}_overlay.mp4").is_file()
        assert (output / f"{sample.sample_id}_landmarks.mp4").is_file()
        assert (output / f"{sample.sample_id}_wrists.png").is_file()
    assert (output / "quality_summary.csv").is_file()


def test_manifest_uses_explicit_labels_and_registry_id(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_video(raw / "unrelated.avi", frames=1)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["video_path", "gloss_id", "signer_id", "recording_id"])
        writer.writeheader()
        writer.writerow({"video_path": "raw/unrelated.avi", "gloss_id": "APNI",
                         "signer_id": "signer_1", "recording_id": "rec_123"})
    sample = discover(raw, manifest)[0]
    assert (sample.sample_id, sample.gloss_id, sample.signer_id, sample.label_source) == (
        "rec_123", "APNI", "signer_1", "manifest")


def test_batch_records_corrupted_video_and_continues(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "broken.mp4").write_bytes(b"not a video")
    make_video(raw / "good.avi", frames=2)
    pose, hand = tmp_path / "pose.task", tmp_path / "hand.task"
    pose.write_bytes(b"test")
    hand.write_bytes(b"test")
    config = PipelineConfig(pose_model=pose, hand_model=hand)
    result = process_batch(discover(raw), tmp_path / "output", config, FakeExtractor)
    assert set(result.status) == {"ok", "error"}
    assert (tmp_path / "output/good.npz").is_file()
