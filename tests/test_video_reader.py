import cv2
import numpy as np
import pytest

from src.video_reader import VideoReader, VideoFrame


def make_video(path, frames=8, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 24))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((24, 32, 3), index * 20, np.uint8))
    writer.release()


def test_valid_reader_order_and_sampling(tmp_path):
    path = tmp_path / "sample.avi"
    make_video(path)
    reader = VideoReader(path)
    frames = list(reader)
    assert [frame.index for frame in frames] == list(range(8))
    assert all(a.timestamp < b.timestamp for a, b in zip(frames, frames[1:]))
    assert reader.info.source_fps == pytest.approx(10)
    assert (reader.info.width, reader.info.height, reader.info.decoded_frames) == (32, 24, 8)
    sampled = list(VideoReader(path, target_fps=5))
    assert [frame.index for frame in sampled] == [0, 2, 4, 6]
    assert [frame.timestamp for frame in sampled] == pytest.approx([frames[i].timestamp for i in [0, 2, 4, 6]])


def test_invalid_video(tmp_path):
    path = tmp_path / "fake.mp4"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Cannot open|No decodable"):
        list(VideoReader(path))


def test_non_monotonic_timestamps_rejected():
    reader = VideoReader("unused.avi")
    frames = [VideoFrame(0, 0.1, np.zeros((1, 1, 3), np.uint8)),
              VideoFrame(1, 0.1, np.zeros((1, 1, 3), np.uint8))]
    with pytest.raises(ValueError, match="non-monotonic"):
        list(reader._select(iter(frames)))


def test_pyav_presentation_timestamps(tmp_path):
    pytest.importorskip("av", exc_type=ImportError)
    path = tmp_path / "sample.avi"
    make_video(path)
    reader = VideoReader(path, decoder="pyav")
    frames = list(reader)
    assert len(frames) == 8
    assert all(a.timestamp < b.timestamp for a, b in zip(frames, frames[1:]))
    assert reader.info.timestamp_source == "pyav_presentation_pts"
