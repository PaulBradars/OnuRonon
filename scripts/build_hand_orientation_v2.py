#!/usr/bin/env python3
"""Calibrate hand-world orientation to pose-world through shared 2D observations.

This is a weak-perspective candidate with measured reprojection diagnostics,
not a claim of calibrated monocular depth or ground-truth palm orientation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.projection_alignment import angle_degrees, fit_orthographic, mean_rotation, palm_basis

POSE_FIT_JOINTS = np.array([11, 12, 13, 14, 15, 16, 23, 24])


def hand_to_avatar_rotation(mapping, torso_basis_pose_world, pose_to_camera, hand_to_camera):
    """Map hand-local axes through camera and the current torso frame."""
    return mapping @ torso_basis_pose_world.T @ pose_to_camera @ hand_to_camera.T


def process(landmark_path: Path, motion_path: Path, output_path: Path, settings=None,
            frame_alignment="legacy") -> dict:
    settings = settings or {"pose_fit_retention_percentile": 80,
                            "max_projection_error_over_hand_span": 0.15,
                            "max_projection_anisotropy": 1.5}
    with np.load(landmark_path, allow_pickle=False) as data, np.load(motion_path, allow_pickle=False) as motion:
        frames = len(data["timestamps_ms"])
        if not np.array_equal(data["timestamps_ms"], motion["timestamps_ms"]):
            raise ValueError("Landmark and motion timestamps differ")
        image_scale = np.array([float(data["width"]), float(data["height"])])
        mapping = motion["source_to_avatar_rotation"].astype(float)
        if frame_alignment not in ("legacy", "torso"):
            raise ValueError(f"Unknown frame alignment: {frame_alignment}")
        pose_fits = []
        for t in range(frames):
            fit = fit_orthographic(data["pose_world"][t, POSE_FIT_JOINTS, :3],
                                   data["pose_normalized"][t, POSE_FIT_JOINTS, :2] * image_scale)
            if fit is not None:
                pose_fits.append(fit)
        if not pose_fits:
            raise ValueError("No usable pose-to-image projection")
        errors = np.array([fit.p95_error_px for fit in pose_fits])
        selected = [fit.source_to_camera for fit, err in zip(pose_fits, errors)
                    if err <= np.percentile(errors, settings["pose_fit_retention_percentile"])]
        pose_to_camera = mean_rotation(np.array(selected))
        output = {"timestamps_ms": data["timestamps_ms"], "pose_to_camera_rotation": pose_to_camera.astype(np.float32),
                  "pipeline_version": np.array("2.1_torso_frame_projection_candidate" if frame_alignment == "torso"
                                               else "2.0_image_projection_candidate")}
        row = {"gloss": landmark_path.parent.name, "video": landmark_path.stem.removesuffix("_landmarks"),
               "frames": frames, "pose_fit_p95_error_median_px": float(np.median(errors))}
        for side in ("left", "right"):
            prefix = f"{side}_"
            transforms = np.full((frames, 3, 3), np.nan, np.float32)
            palm = np.full((frames, 3, 3), np.nan, np.float32)
            fit_error = np.full(frames, np.nan, np.float32)
            anisotropy = np.full(frames, np.nan, np.float32)
            normalized_error = np.full(frames, np.nan, np.float32)
            accepted = np.zeros(frames, bool)
            for t in range(frames):
                if not data[f"{side}_hand_valid"][t]:
                    continue
                hand_world = data[f"{side}_hand_world"][t, :, :3]
                hand_image = data[f"{side}_hand_normalized"][t, :, :2] * image_scale
                fit = fit_orthographic(hand_world, hand_image)
                basis = palm_basis(hand_world)
                if fit is None or basis is None:
                    continue
                span = np.linalg.norm(np.nanmax(hand_image, axis=0) - np.nanmin(hand_image, axis=0))
                fit_error[t] = fit.p95_error_px
                anisotropy[t] = fit.anisotropy
                normalized_error[t] = fit.p95_error_px / span if span > 1e-8 else np.nan
                # A proper rotation maps hand-world columns into avatar-world.
                if frame_alignment == "torso":
                    torso_basis = motion["torso_basis_pose_world"][t].astype(float)
                    if not np.isfinite(torso_basis).all():
                        continue
                    transform = hand_to_avatar_rotation(mapping, torso_basis, pose_to_camera,
                                                        fit.source_to_camera)
                else:
                    transform = mapping @ pose_to_camera @ fit.source_to_camera.T
                transforms[t] = transform
                palm[t] = transform @ basis
                # These are screening thresholds, not model confidence scores.
                accepted[t] = bool(normalized_error[t] <= settings["max_projection_error_over_hand_span"]
                                   and fit.anisotropy <= settings["max_projection_anisotropy"])
            output[prefix + "world_to_avatar_rotation"] = transforms
            output[prefix + "palm_basis_avatar"] = palm
            output[prefix + "projection_p95_error_px"] = fit_error
            output[prefix + "projection_anisotropy"] = anisotropy
            output[prefix + "projection_error_over_span"] = normalized_error
            output[prefix + "orientation_accepted"] = accepted
            jumps = [angle_degrees(palm[t - 1], palm[t]) for t in range(1, frames)
                     if accepted[t - 1] and accepted[t]]
            good_error = normalized_error[np.isfinite(normalized_error)]
            row[prefix + "fit_frames"] = int(np.isfinite(fit_error).sum())
            row[prefix + "accepted_frames"] = int(accepted.sum())
            row[prefix + "projection_error_over_span_median"] = float(np.median(good_error)) if len(good_error) else None
            row[prefix + "orientation_jump_p95_deg"] = float(np.percentile(jumps, 95)) if jumps else None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            with np.load(output_path, allow_pickle=False) as existing:
                if set(existing.files) != set(output) or any(not np.array_equal(existing[k], v, equal_nan=True)
                                                             for k, v in output.items() if v.dtype.kind in "fc"):
                    raise ValueError(f"Existing orientation output differs: {output_path}")
            row["status"] = "existing_verified"
        else:
            np.savez_compressed(output_path, **output)
            row["status"] = "created"
        return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmark-root", type=Path, action="append", default=[])
    parser.add_argument("--motion-root", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/hand_orientation_v2_corrected"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/hand_orientation_v2_corrected"))
    parser.add_argument("--config", type=Path, default=Path("configs/reconstruction_v2.json"))
    parser.add_argument("--frame-alignment", choices=("legacy", "torso"), default="legacy")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))["orientation"]
    roots = args.landmark_root or [Path("data/landmarks_v2_corrected")]
    motions = args.motion_root or [Path("data/processed/motion_v2_corrected")]
    rows = []
    for root in roots:
        for landmarks in sorted(root.glob("*/*_landmarks.npz")):
            video = landmarks.stem.removesuffix("_landmarks")
            candidates = [motion_root / landmarks.parent.name / f"{video}_motion_v2.npz" for motion_root in motions]
            motion = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
            output = args.output_root / landmarks.parent.name / f"{video}_hand_orientation_v2.npz"
            try:
                row = process(landmarks, motion, output, settings, args.frame_alignment)
                row["error"] = ""
                print(row["status"].upper(), landmarks)
            except (OSError, ValueError, KeyError) as exc:
                row = {"gloss": landmarks.parent.name, "video": video, "error": str(exc)}
                print("ERROR", landmarks, exc)
            rows.append(row)
    args.report_root.mkdir(parents=True, exist_ok=True)
    (args.report_root / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.report_root / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    return int(any(row["error"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
