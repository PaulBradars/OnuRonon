"""Per-frame and per-sample technical quality metrics."""

import numpy as np


def frame_quality(frame: dict) -> dict:
    present = {part: bool(frame[f"{part}_valid"].any()) for part in ("pose", "left_hand", "right_hand")}
    if "face_valid" in frame:
        present["face"] = bool(frame["face_valid"].any())
    missing = sum(int((~frame[f"{part}_valid"]).sum()) for part in present)
    return {"detected": present, "missing_landmarks": missing,
            "hand_assignment_ambiguous": bool(frame["hand_assignment_ambiguous"])}


def jump_flags(xyz: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """Per-frame jump flags in normalized image coordinates, not real speed."""
    flags = np.zeros(len(xyz), dtype=bool)
    if len(xyz) < 2:
        return flags
    common = valid[1:] & valid[:-1]
    delta = np.linalg.norm(xyz[1:, :, :2] - xyz[:-1, :, :2], axis=2)
    flags[1:] = np.any(common & (delta > threshold), axis=1)
    return flags


def quality_summary(arrays: dict, jump_threshold: float, warnings: list[str]) -> dict:
    count = len(arrays["timestamps"])
    pose = arrays["pose_valid"].any(axis=1)
    left = arrays["left_hand_valid"].any(axis=1)
    right = arrays["right_hand_valid"].any(axis=1)
    pct = lambda value: round(100 * int(value.sum()) / count, 2) if count else 0.0
    jumps = np.zeros(count, bool)
    for part in ("pose", "left_hand", "right_hand"):
        jumps |= jump_flags(arrays[f"{part}_image_xyz"], arrays[f"{part}_valid"], jump_threshold)
    missing = arrays["missing_landmark_count"]
    result = {
        "processed_frames": count, "pose_detected_pct": pct(pose),
        "left_hand_detected_pct": pct(left), "right_hand_detected_pct": pct(right),
        "both_hands_detected_pct": pct(left & right),
        "missing_landmarks_mean": float(missing.mean()) if count else 0.0,
        "missing_landmarks_max": int(missing.max()) if count else 0,
        "large_motion_discontinuities": int(jumps.sum()),
        "ambiguous_hand_assignment_frames": int(arrays["hand_assignment_ambiguous"].sum()),
        "decoding_warnings": list(warnings),
    }
    if "face_valid" in arrays:
        result["face_detected_pct"] = pct(arrays["face_valid"].any(axis=1))
    arrays["large_motion_jump"] = jumps
    return result
