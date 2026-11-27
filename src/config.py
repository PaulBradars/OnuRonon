"""Validated processing settings."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    pose_model: Path = Path("models/pose_landmarker_full.task")
    hand_model: Path = Path("models/hand_landmarker.task")
    face_model: Path = Path("models/face_landmarker.task")
    face: bool = False
    blendshapes: bool = False
    decoder: str = "opencv"
    target_fps: float | None = None
    overlay: bool = False
    landmarks_video: bool = False
    wrist_plot: bool = False
    jump_threshold: float = 0.25
    min_handedness: float = 0.5
    interpolate_short_gaps: int = 0

    def __post_init__(self):
        if self.decoder not in {"opencv", "pyav"}:
            raise ValueError("decoder must be opencv or pyav")
        if self.target_fps is not None and self.target_fps <= 0:
            raise ValueError("target_fps must be positive")
        if not 0 <= self.min_handedness <= 1:
            raise ValueError("min_handedness must be in [0, 1]")
        if self.jump_threshold <= 0:
            raise ValueError("jump_threshold must be positive")
        if self.interpolate_short_gaps < 0:
            raise ValueError("interpolate_short_gaps must be nonnegative")
        if self.blendshapes and not self.face:
            raise ValueError("blendshapes require face extraction")
        for name in ("pose_model", "hand_model") + (("face_model",) if self.face else ()):
            path = Path(getattr(self, name))
            if not path.is_file():
                raise FileNotFoundError(f"Missing model: {path}. Run python -m scripts.download_models")
