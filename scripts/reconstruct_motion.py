#!/usr/bin/env python3
"""Reconstruct landmark tracks while retaining every source NPZ array.

Hand-world coordinates remain hand centered. The fixed-length arm geometry is
an experimental candidate, not a calibrated avatar target or training label.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CHANNELS = (
    "pose_world",
    "pose_normalized",
    "left_hand_world",
    "right_hand_world",
    "left_hand_normalized",
    "right_hand_normalized",
)
ARMS = {"left": (11, 13, 15), "right": (12, 14, 16)}
EPS = 1e-9


def contiguous_runs(mask: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    return np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)


def fill_short_gaps(points: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate XYZ only for short gaps bracketed by finite observations."""
    result = points.copy()
    filled = np.zeros(points.shape[:2], dtype=bool)
    for joint in range(points.shape[1]):
        observed = np.flatnonzero(np.isfinite(points[:, joint, :3]).all(axis=1))
        for before, after in zip(observed[:-1], observed[1:]):
            gap = int(after - before - 1)
            if not 1 <= gap <= max_gap:
                continue
            start, end = points[before, joint, :3], points[after, joint, :3]
            for offset in range(1, gap + 1):
                weight = offset / (gap + 1)
                result[before + offset, joint, :3] = (1 - weight) * start + weight * end
                filled[before + offset, joint] = True
    return result, filled


def polynomial_filter(values: np.ndarray, window: int) -> np.ndarray:
    """Local quadratic least-squares filter with shifted boundary windows."""
    length = len(values)
    width = min(window, length)
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return values.copy()
    result = values.copy()
    half = width // 2
    for index in range(length):
        start = max(0, min(index - half, length - width))
        x = np.arange(start, start + width, dtype=float) - index
        design = np.column_stack((np.ones(width), x, x * x))
        result[index] = np.linalg.lstsq(design, values[start:start + width], rcond=None)[0][0]
    return result


def temporal_reconstruct(
    data: np.ndarray, window: int, max_gap: int, max_change_fraction: float = 0.035
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill short gaps, then conservatively smooth finite contiguous XYZ runs."""
    if data.ndim != 3 or data.shape[2] < 3 or not np.issubdtype(data.dtype, np.floating):
        raise ValueError(f"Expected floating (T,J,>=3) channel, got {data.shape} {data.dtype}")
    points, filled = fill_short_gaps(data.astype(np.float64), max_gap)
    result = points.copy()
    positions = points[:, :, :3]
    usable = np.isfinite(positions).all(axis=2)

    spreads = []
    for frame in positions:
        xyz = frame[np.isfinite(frame).all(axis=1)]
        if len(xyz) >= 2:
            center = np.median(xyz, axis=0)
            spreads.append(float(np.median(np.linalg.norm(xyz - center, axis=1))))
    scale = float(np.median(spreads)) if spreads else 1.0
    cap = max(scale * max_change_fraction, 1e-8)

    for joint in range(positions.shape[1]):
        for run in contiguous_runs(usable[:, joint]):
            if len(run) < 3:
                continue
            raw = positions[run, joint]
            smooth = np.column_stack([
                polynomial_filter(raw[:, axis], window) for axis in range(3)
            ])
            steps = np.linalg.norm(np.diff(raw, axis=0), axis=1)
            speed = np.empty(len(raw))
            speed[0], speed[-1] = steps[0], steps[-1]
            if len(raw) > 2:
                speed[1:-1] = (steps[:-1] + steps[1:]) / 2
            baseline = float(np.median(steps)) + EPS
            blend = 0.8 / (1 + (speed / (2.5 * baseline)) ** 2)
            adjustment = blend[:, None] * (smooth - raw)
            magnitude = np.linalg.norm(adjustment, axis=1)
            ratio = np.minimum(1.0, cap / (magnitude + EPS))
            result[run, joint, :3] = raw + adjustment * ratio[:, None]
    return result.astype(data.dtype), filled, usable


def bone_stats(pose: np.ndarray) -> dict[str, float | None]:
    stats: dict[str, float | None] = {}
    for side, (shoulder, elbow, wrist) in ARMS.items():
        for label, a, b in (("upper", shoulder, elbow), ("forearm", elbow, wrist)):
            lengths = np.linalg.norm(pose[:, a, :3] - pose[:, b, :3], axis=1)
            lengths = lengths[np.isfinite(lengths) & (lengths > EPS)]
            prefix = f"{side}_{label}_length"
            stats[f"{prefix}_median"] = float(np.median(lengths)) if len(lengths) else None
            stats[f"{prefix}_cv_pct"] = (
                float(100 * np.std(lengths) / np.mean(lengths)) if len(lengths) else None
            )
    return stats


def geometric_arm_candidate(pose: np.ndarray) -> np.ndarray:
    """Fit median arm lengths; preserve wrist when reachable, adjust it otherwise."""
    result = pose.copy()
    for shoulder, elbow, wrist in ARMS.values():
        upper = np.linalg.norm(pose[:, elbow, :3] - pose[:, shoulder, :3], axis=1)
        lower = np.linalg.norm(pose[:, wrist, :3] - pose[:, elbow, :3], axis=1)
        upper = upper[np.isfinite(upper) & (upper > EPS)]
        lower = lower[np.isfinite(lower) & (lower > EPS)]
        if not len(upper) or not len(lower):
            continue
        length1, length2 = float(np.median(upper)), float(np.median(lower))
        previous_pole = None
        for frame in range(len(pose)):
            start, measured_elbow, measured_wrist = pose[frame, [shoulder, elbow, wrist], :3]
            if not np.isfinite([start, measured_elbow, measured_wrist]).all():
                continue
            ray = measured_wrist - start
            distance = float(np.linalg.norm(ray))
            if distance < EPS:
                continue
            axis = ray / distance
            safe_distance = float(np.clip(distance, abs(length1 - length2) + 1e-6, length1 + length2 - 1e-6))
            new_wrist = start + axis * safe_distance
            center_distance = (length1 * length1 - length2 * length2 + safe_distance * safe_distance) / (2 * safe_distance)
            center = start + axis * center_distance
            radius = float(np.sqrt(max(0.0, length1 * length1 - center_distance * center_distance)))
            pole = measured_elbow - center
            pole -= axis * np.dot(pole, axis)
            pole_length = float(np.linalg.norm(pole))
            if pole_length < EPS and previous_pole is not None:
                pole = previous_pole - axis * np.dot(previous_pole, axis)
                pole_length = float(np.linalg.norm(pole))
            if pole_length < EPS:
                reference = np.eye(3)[np.argmin(np.abs(axis))]
                pole = reference - axis * np.dot(reference, axis)
                pole_length = float(np.linalg.norm(pole))
            pole /= pole_length
            previous_pole = pole
            result[frame, elbow, :3] = center + radius * pole
            result[frame, wrist, :3] = new_wrist
    return result


def distance_metrics(original: np.ndarray, changed: np.ndarray, mask: np.ndarray) -> tuple[float | None, float | None]:
    distances = np.linalg.norm(changed[:, :, :3] - original[:, :, :3], axis=2)
    valid = distances[mask & np.isfinite(distances)]
    if not len(valid):
        return None, None
    return float(np.mean(valid)), float(np.max(valid))


def reconstruct_file(input_file: Path, output_file: Path, window: int, max_gap: int) -> dict:
    with np.load(input_file, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    missing = [channel for channel in CHANNELS if channel not in arrays]
    if missing:
        raise ValueError(f"Missing channels: {', '.join(missing)}")
    frames = arrays[CHANNELS[0]].shape[0]
    if any(arrays[channel].shape[0] != frames for channel in CHANNELS):
        raise ValueError("Channel frame counts do not match")

    metrics: dict = {"gloss": input_file.parent.name, "video": input_file.stem.removesuffix("_landmarks"), "frames": frames, "source": str(input_file)}
    for channel in CHANNELS:
        original = arrays[channel]
        reconstructed, filled, usable = temporal_reconstruct(original, window, max_gap)
        observed = np.isfinite(original[:, :, :3]).all(axis=2)
        arrays[f"{channel}_reconstructed"] = reconstructed
        arrays[f"{channel}_filled_mask"] = filled
        arrays[f"{channel}_usable_mask"] = usable
        mean, maximum = distance_metrics(original, reconstructed, observed)
        metrics[f"{channel}_observed_pct"] = float(100 * np.mean(observed)) if observed.size else None
        metrics[f"{channel}_usable_pct"] = float(100 * np.mean(usable)) if usable.size else None
        metrics[f"{channel}_filled_points"] = int(np.sum(filled))
        metrics[f"{channel}_adjustment_mean"] = mean
        metrics[f"{channel}_adjustment_max"] = maximum

    pose = arrays["pose_world_reconstructed"]
    if pose.shape[1] < 17:
        raise ValueError("pose_world requires at least 17 joints for arm geometry")
    arrays["pose_world_arm_constrained_candidate"] = geometric_arm_candidate(pose)
    metrics.update(bone_stats(pose))
    for side, (_, elbow, wrist) in ARMS.items():
        for label, joint in (("elbow", elbow), ("wrist", wrist)):
            before = pose[:, joint:joint + 1]
            after = arrays["pose_world_arm_constrained_candidate"][:, joint:joint + 1]
            observed = np.isfinite(before[:, :, :3]).all(axis=2)
            mean, maximum = distance_metrics(before, after, observed)
            metrics[f"{side}_{label}_candidate_displacement_mean"] = mean
            metrics[f"{side}_{label}_candidate_displacement_max"] = maximum

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file, **arrays)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("data/landmarks"))
    parser.add_argument("--output-root", type=Path, default=Path("data/reconstructed"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/reconstruction_v1"))
    parser.add_argument("--gloss", help="Process one gloss; omit for all available glosses")
    parser.add_argument("--window", type=int, default=5, help="Odd local polynomial window")
    parser.add_argument("--max-gap", type=int, default=2, help="Maximum interpolated gap in frames")
    args = parser.parse_args()
    if args.window < 3 or args.window % 2 == 0:
        parser.error("--window must be an odd integer of at least 3")
    if args.max_gap < 0:
        parser.error("--max-gap must be nonnegative")

    pattern = f"{args.gloss}/*_landmarks.npz" if args.gloss else "*/*_landmarks.npz"
    files = sorted(args.input_root.glob(pattern))
    if not files:
        parser.error(f"No landmark files matched {args.input_root / pattern}")
    results = []
    for input_file in files:
        output_file = args.output_root / input_file.parent.name / f"{input_file.stem}_reconstructed.npz"
        try:
            row = reconstruct_file(input_file, output_file, args.window, args.max_gap)
            row["error"] = None
            print(f"OK {input_file} -> {output_file}")
        except (OSError, ValueError, KeyError) as error:
            row = {"gloss": input_file.parent.name, "video": input_file.stem.removesuffix("_landmarks"), "source": str(input_file), "error": str(error)}
            print(f"ERROR {input_file}: {error}")
        results.append(row)

    args.report_root.mkdir(parents=True, exist_ok=True)
    settings = {"input_root": str(args.input_root), "output_root": str(args.output_root), "report_root": str(args.report_root), "gloss": args.gloss, "window": args.window, "max_gap": args.max_gap}
    (args.report_root / "results.json").write_text(json.dumps({"settings": settings, "results": results}, indent=2), encoding="utf-8")
    columns = list(dict.fromkeys(key for row in results for key in row))
    with (args.report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    print(f"Report: {args.report_root} ({len(results)} videos)")
    return 1 if any(row["error"] for row in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
