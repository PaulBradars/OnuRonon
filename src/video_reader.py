"""Streaming decoding with explicit presentation-time provenance."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator
import math

import cv2
import numpy as np


@dataclass
class VideoFrame:
    index: int
    timestamp: float
    bgr: np.ndarray


@dataclass
class VideoInfo:
    source_fps: float | None = None
    width: int = 0
    height: int = 0
    reported_frames: int = 0
    timestamp_source: str = ""
    warnings: list[str] = field(default_factory=list)
    decoded_frames: int = 0


class VideoReader:
    def __init__(self, path: Path, decoder: str = "opencv", target_fps: float | None = None):
        self.path = Path(path)
        self.decoder = decoder
        self.target_fps = target_fps
        self.info = VideoInfo()

    def __iter__(self) -> Iterator[VideoFrame]:
        if self.decoder == "pyav":
            yield from self._pyav()
        elif self.decoder == "opencv":
            yield from self._opencv()
        else:
            raise ValueError(f"Unknown decoder: {self.decoder}")

    def _select(self, decoded: Iterator[VideoFrame]) -> Iterator[VideoFrame]:
        next_time = -math.inf
        last = -math.inf
        for frame in decoded:
            self.info.decoded_frames += 1
            if not math.isfinite(frame.timestamp) or frame.timestamp <= last:
                raise ValueError(f"Invalid or non-monotonic presentation timestamp at frame {frame.index}")
            last = frame.timestamp
            if self.target_fps is None or frame.timestamp + 1e-9 >= next_time:
                yield frame
                next_time = frame.timestamp + (1 / self.target_fps if self.target_fps else 0)
        if not self.info.decoded_frames:
            raise ValueError(f"No decodable frames: {self.path}")
        if self.info.reported_frames and self.info.decoded_frames < self.info.reported_frames:
            self.info.warnings.append(f"Decoded {self.info.decoded_frames} of {self.info.reported_frames} reported frames")

    def _opencv(self) -> Iterator[VideoFrame]:
        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open video: {self.path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid source FPS: {self.path}")
            self.info.source_fps = fps
            self.info.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.info.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.info.reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.info.timestamp_source = "opencv_pos_msec_with_index_fallback"

            def decoded():
                index = 0
                previous = -math.inf
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
                    if not math.isfinite(timestamp) or (index and timestamp <= previous):
                        timestamp = index / fps
                        if "OpenCV timestamps invalid; used frame index / FPS" not in self.info.warnings:
                            self.info.warnings.append("OpenCV timestamps invalid; used frame index / FPS")
                        self.info.timestamp_source = "index_over_fps_fallback"
                    previous = timestamp
                    yield VideoFrame(index, timestamp, frame)
                    index += 1

            yield from self._select(decoded())
        finally:
            cap.release()

    def _pyav(self) -> Iterator[VideoFrame]:
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("PyAV is optional; install with pip install av") from exc
        try:
            with av.open(str(self.path)) as container:
                stream = container.streams.video[0]
                rate = stream.average_rate or stream.base_rate
                self.info.source_fps = float(rate) if rate else None
                self.info.width, self.info.height = stream.width, stream.height
                self.info.reported_frames = stream.frames or 0
                self.info.timestamp_source = "pyav_presentation_pts"

                def decoded():
                    for index, frame in enumerate(container.decode(stream)):
                        if frame.pts is None or frame.time_base is None:
                            raise ValueError(f"Missing presentation timestamp at frame {index}")
                        yield VideoFrame(index, float(frame.pts * frame.time_base), frame.to_ndarray(format="bgr24"))

                yield from self._select(decoded())
        except (OSError, IndexError) as exc:
            raise ValueError(f"Cannot decode video: {self.path}: {exc}") from exc
