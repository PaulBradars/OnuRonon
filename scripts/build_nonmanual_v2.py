#!/usr/bin/env python3
"""Preserve face features and create a candidate relative head rotation track."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.projection_alignment import mean_rotation
from src.rotation_math import matrix_to_quat, pure_rotation, quat_angle_degrees, sign_continuity
from scripts.inspect_vrm_rest_pose import get_world_transform, load_gltf


def head_rest(path):
    gltf = load_gltf(path)
    nodes = gltf["nodes"]
    bones = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
    head = bones["head"]["node"]
    parents = {child: parent for parent, node in enumerate(nodes) for child in node.get("children", [])}
    cache = {}
    parent_rest = pure_rotation(get_world_transform(parents[head], nodes, parents, cache))
    head_world_rest = pure_rotation(get_world_transform(head, nodes, parents, cache))
    return parent_rest, head_world_rest


def head_quaternions(face_matrices, valid, parent_rest, head_world_rest):
    rotations = np.full((len(valid), 3, 3), np.nan, float)
    for t in np.flatnonzero(valid):
        matrix = face_matrices[t]
        if np.isfinite(matrix).all():
            rotations[t] = pure_rotation(matrix)
    usable = np.isfinite(rotations).all(axis=(1, 2))
    if not usable.any():
        return np.full((len(valid), 4), np.nan, np.float32), usable, np.full(len(valid), np.nan), None
    reference = mean_rotation(rotations[usable])
    quats = np.full((len(valid), 4), np.nan, np.float32)
    jumps = np.full(len(valid), np.nan, np.float32)
    for t in np.flatnonzero(usable):
        relative = rotations[t] @ reference.T
        target_local = parent_rest.T @ relative @ head_world_rest
        quats[t] = matrix_to_quat(target_local)
    quats = sign_continuity(quats)
    for t in range(1, len(valid)):
        if usable[t] and usable[t - 1]:
            jumps[t] = quat_angle_degrees(quats[t - 1], quats[t])
    return quats, usable, jumps, reference


def process(face_path, motion_path, output_path, rig):
    with np.load(face_path, allow_pickle=False) as face, np.load(motion_path, allow_pickle=False) as motion:
        if not np.array_equal(face["timestamps_ms"], motion["timestamps_ms"]):
            raise ValueError("Face and motion timestamps differ")
        head, usable, jumps, reference = head_quaternions(
            face["face_transform_crop_camera"], face["face_detected"], *rig)
        # Torso axes are retained as a canonical channel. Applying them to the
        # VRM chest would also require re-solving arm quaternions in that parent.
        torso = motion["torso_basis_pose_world"].astype(float)
        mapping = motion["source_to_avatar_rotation"].astype(float)
        torso_avatar = np.einsum("ij,tjk->tik", mapping, torso)
        torso_usable = np.isfinite(torso_avatar).all(axis=(1, 2))
        torso_reference = mean_rotation(torso_avatar[torso_usable]) if torso_usable.any() else np.full((3, 3), np.nan)
        torso_delta = np.full_like(torso_avatar, np.nan)
        torso_delta[torso_usable] = torso_avatar[torso_usable] @ torso_reference.T
        output = {"timestamps_ms": face["timestamps_ms"], "face_image_xy": face["face_image_xy"],
                  "face_detected": face["face_detected"], "face_blendshape_names": face["face_blendshape_names"],
                  "face_blendshape_scores": face["face_blendshape_scores"],
                  "face_crop_box_px": face["face_crop_box_px"], "head_local_quat_candidate": head,
                  "head_valid": usable, "head_angular_jump_deg": jumps,
                  "head_reference_face_camera_rotation": reference if reference is not None else np.full((3, 3), np.nan),
                  "torso_avatar_delta_candidate": torso_delta.astype(np.float32),
                  "torso_valid": torso_usable, "torso_avatar_application_validated": np.array(False),
                  "pipeline_version": np.array("2.0_nonmanual_candidate")}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        with np.load(output_path, allow_pickle=False) as saved:
            if set(saved.files) != set(output) or any(
                not np.array_equal(saved[key], value, equal_nan=True) if value.dtype.kind in "fc"
                else not np.array_equal(saved[key], value)
                for key, value in output.items()
            ):
                raise ValueError(f"Existing nonmanual output differs: {output_path}")
        status = "existing_verified"
    else:
        np.savez_compressed(output_path, **output)
        status = "created"
    valid_jumps = jumps[np.isfinite(jumps)]
    return {"gloss": face_path.parent.name, "video": face_path.stem.removesuffix("_face_roi_v2"),
            "frames": len(usable), "head_valid_frames": int(usable.sum()),
            "head_jump_p95_deg": float(np.percentile(valid_jumps, 95)) if len(valid_jumps) else None,
            "head_jump_over_20_deg": int(np.sum(valid_jumps > 20)),
            "blendshape_count": len(output["face_blendshape_names"]), "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face-root", type=Path, default=Path("data/processed/face_roi_v2"))
    parser.add_argument("--motion-root", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, default=Path("data/processed/nonmanual_v2"))
    parser.add_argument("--report-root", type=Path, default=Path("data/quality_reports/nonmanual_v2"))
    parser.add_argument("--avatar", type=Path, default=Path("assets/avatar/avatar.vrm"))
    args = parser.parse_args()
    motions = args.motion_root or [Path("data/processed/motion_v2_corrected")]
    rig = head_rest(args.avatar)
    rows = []
    for face in sorted(args.face_root.glob("*/*_face_roi_v2.npz")):
        gloss = face.parent.name
        video = face.stem.removesuffix("_face_roi_v2")
        candidates = [root / gloss / f"{video}_motion_v2.npz" for root in motions]
        motion = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        output = args.output_root / gloss / f"{video}_nonmanual_v2.npz"
        try:
            row = process(face, motion, output, rig)
            row["error"] = ""
            print(row["status"].upper(), face)
        except (OSError, ValueError, KeyError) as exc:
            row = {"gloss": gloss, "video": video, "error": str(exc)}
            print("ERROR", face, exc)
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
