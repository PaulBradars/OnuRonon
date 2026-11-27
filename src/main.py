"""CLI: python -m src.main --input data/raw --output data/processed"""

import argparse
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .dataset_writer import SCHEMA_VERSION, save_sample
from .landmark_extractor import LandmarkExtractor
from .quality_control import frame_quality, quality_summary
from .video_reader import VideoReader
from .visualization import diagnostic_video, draw_landmarks, open_writer, wrist_plot

EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class Sample:
    path: Path
    sample_id: str
    gloss_id: str
    signer_id: str
    label_source: str


def _sample_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"sample_id must use letters, digits, underscores or hyphens: {value!r}")
    return value


def discover(input_path: Path, manifest: Path | None = None, manifest_root: Path | None = None) -> list[Sample]:
    input_path = Path(input_path)
    if manifest:
        manifest = Path(manifest)
        table = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        required = {"video_path", "gloss_id", "signer_id"}
        if not required <= set(table.columns) or not ({"sample_id", "recording_id"} & set(table.columns)):
            raise ValueError("Manifest needs video_path, gloss_id, signer_id, and sample_id or recording_id")
        base = Path(manifest_root) if manifest_root else manifest.parent
        samples = []
        for row in table.to_dict("records"):
            path = Path(row["video_path"])
            if not path.is_absolute():
                path = base / path
            samples.append(Sample(path.resolve(), _sample_id(row.get("sample_id") or row.get("recording_id", "")),
                                  row["gloss_id"], row["signer_id"] or "unknown", "manifest"))
    elif input_path.is_file():
        samples = [Sample(input_path.resolve(), _sample_id(input_path.stem),
                          input_path.parent.name, "unknown", "directory_inferred")]
    elif input_path.is_dir():
        paths = sorted(path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS)
        samples = [Sample(path.resolve(), _sample_id(path.stem), path.parent.name,
                          "unknown", "directory_inferred") for path in paths]
    else:
        raise FileNotFoundError(input_path)
    ids = [sample.sample_id for sample in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs; supply a manifest with unique IDs")
    if not samples:
        raise ValueError("No videos found")
    return samples


def _model_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stack(frames: list[dict], timestamps: list[float], indices: list[int]) -> dict:
    keys = [key for key in frames[0] if key != "face_blendshapes"]
    arrays = {key: np.stack([frame[key] for frame in frames]) for key in keys}
    arrays["timestamps"] = np.asarray(timestamps, np.float64)
    arrays["source_frame_indices"] = np.asarray(indices, np.int64)
    arrays["missing_landmark_count"] = np.asarray([frame_quality(frame)["missing_landmarks"] for frame in frames], np.int32)
    for part in ("pose", "left_hand", "right_hand") + (("face",) if "face_valid" in frames[0] else ()):
        arrays[f"{part}_detected"] = arrays[f"{part}_valid"].any(axis=1)
    if "face_blendshapes" in frames[0]:
        names = sorted({name for frame in frames for name in frame["face_blendshapes"]})
        arrays["face_blendshape_names"] = np.asarray(names, dtype="U64")
        arrays["face_blendshape_scores"] = np.asarray(
            [[frame["face_blendshapes"].get(name, np.nan) for name in names] for frame in frames], dtype=np.float32)
        if not names:
            arrays["face_blendshape_scores"] = np.empty((len(frames), 0), np.float32)
    return arrays


def process_sample(sample: Sample, output: Path, config: PipelineConfig, extractor_factory=LandmarkExtractor) -> dict:
    logger = logging.getLogger(__name__)
    reader = VideoReader(sample.path, config.decoder, config.target_fps)
    frames, times, indices = [], [], []
    writer = None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    planned = [output / f"{sample.sample_id}{suffix}" for suffix in (
        ".npz", ".json", "_overlay.mp4", "_landmarks.mp4", "_wrists.png")]
    if any(path.exists() for path in planned):
        raise FileExistsError(f"Output already exists for {sample.sample_id}; use a new output directory")
    try:
        with extractor_factory(config) as extractor:
            for video_frame in reader:
                data = extractor.extract(video_frame.bgr, video_frame.timestamp)
                frames.append(data)
                times.append(video_frame.timestamp)
                indices.append(video_frame.index)
                if config.overlay:
                    if writer is None:
                        playback_fps = config.target_fps or reader.info.source_fps or 30.0
                        writer = open_writer(output / f"{sample.sample_id}_overlay.mp4", playback_fps,
                                             reader.info.width, reader.info.height)
                    writer.write(draw_landmarks(video_frame.bgr.copy(), data, video_frame.index,
                                                video_frame.timestamp, config.face))
                if len(frames) % 50 == 0:
                    logger.info("%s: processed %d frames", sample.sample_id, len(frames))
    finally:
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No frames were processed")
    arrays = _stack(frames, times, indices)
    intervals = np.diff(arrays["timestamps"])
    processed_fps = float(1 / np.median(intervals)) if len(intervals) else float(reader.info.source_fps or 1)
    warnings = list(reader.info.warnings)
    if config.overlay or config.landmarks_video:
        warnings.append("MP4 visualization uses constant FPS; source timestamps remain exact in NPZ")
    quality = quality_summary(arrays, config.jump_threshold, warnings)
    metadata = {
        "sample_id": sample.sample_id, "gloss_id": sample.gloss_id, "signer_id": sample.signer_id,
        "label_source": sample.label_source, "source_video": sample.path.name,
        "source_path": str(sample.path), "source_fps": reader.info.source_fps,
        "processed_fps": processed_fps, "frame_count": len(frames),
        "source_decoded_frames": reader.info.decoded_frames,
        "image_width": reader.info.width, "image_height": reader.info.height,
        "timestamp_source": reader.info.timestamp_source,
        "landmark_schema_version": SCHEMA_VERSION,
        "coordinate_systems": {
            "pose_image_xyz": "normalized image x/y; model relative z",
            "pose_world_xyz": "MediaPipe pose world estimate in meters, origin near hip center",
            "left_hand_image_xyz": "normalized image x/y; model relative z",
            "right_hand_image_xyz": "normalized image x/y; model relative z",
            "left_hand_world_xyz": "MediaPipe hand world estimate in meters, hand-centered origin",
            "right_hand_world_xyz": "MediaPipe hand world estimate in meters, hand-centered origin",
            "face_image_xyz": "normalized image x/y; model relative z" if config.face else "disabled",
            "face_transform_matrix": "MediaPipe facial transformation matrix, separate face geometry frame" if config.face else "disabled",
        },
        "mediapipe_model": {
            name: {"file": str(path), "sha256": _model_digest(path)}
            for name, path in (("pose", config.pose_model), ("hand", config.hand_model)) +
            ((("face", config.face_model),) if config.face else ())
        },
        "quality_summary": quality,
        "diagnostic_interpolation_max_gap_frames": config.interpolate_short_gaps,
    }
    save_sample(output, sample.sample_id, arrays, metadata)
    if config.landmarks_video:
        diagnostic_video(output / f"{sample.sample_id}_landmarks.mp4", arrays,
                         config.target_fps or processed_fps, reader.info.width, reader.info.height,
                         config.interpolate_short_gaps)
    if config.wrist_plot:
        wrist_plot(output / f"{sample.sample_id}_wrists.png", arrays)
    return metadata


def process_batch(samples: list[Sample], output: Path, config: PipelineConfig,
                  extractor_factory=LandmarkExtractor) -> pd.DataFrame:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "processing.log", encoding="utf-8")])
    rows = []
    for number, sample in enumerate(samples, 1):
        logging.info("[%d/%d] %s", number, len(samples), sample.path)
        try:
            metadata = process_sample(sample, output, config, extractor_factory)
            rows.append({"sample_id": sample.sample_id, "gloss_id": sample.gloss_id,
                         "signer_id": sample.signer_id, "video_path": str(sample.path),
                         "status": "ok", "error": "", **metadata["quality_summary"]})
        except Exception as exc:
            logging.exception("Failed: %s", sample.path)
            rows.append({"sample_id": sample.sample_id, "gloss_id": sample.gloss_id,
                         "signer_id": sample.signer_id, "video_path": str(sample.path),
                         "status": "error", "error": str(exc)})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "quality_summary.csv", index=False)
    return frame


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Extract MediaPipe Tasks landmarks from BdSL videos")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-root", type=Path, help="Base directory for relative manifest video paths")
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_full.task"))
    parser.add_argument("--hand-model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--face-model", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--face", action="store_true")
    parser.add_argument("--blendshapes", action="store_true")
    parser.add_argument("--decoder", choices=["opencv", "pyav"], default="opencv")
    parser.add_argument("--target-fps", type=float)
    parser.add_argument("--visualize", action="store_true", help="Write overlay, landmark-only MP4 and wrist plot")
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--landmarks-video", action="store_true")
    parser.add_argument("--wrist-plot", action="store_true")
    parser.add_argument("--interpolate-short-gaps", type=int, default=0,
                        help="Diagnostic landmark-only video only; source NPZ stays unchanged")
    args = parser.parse_args(argv)
    config = PipelineConfig(pose_model=args.pose_model, hand_model=args.hand_model,
                            face_model=args.face_model, face=args.face, blendshapes=args.blendshapes,
                            decoder=args.decoder, target_fps=args.target_fps,
                            overlay=args.visualize or args.overlay,
                            landmarks_video=args.visualize or args.landmarks_video,
                            wrist_plot=args.visualize or args.wrist_plot,
                            interpolate_short_gaps=args.interpolate_short_gaps)
    samples = discover(args.input, args.manifest, args.manifest_root)
    result = process_batch(samples, args.output, config)
    print(result[["sample_id", "status", "error"]].to_string(index=False))
    return 1 if (result.status == "error").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
