"""Estimate a shared image frame without conflating MediaPipe world origins.

Coordinates are row vectors. Camera x points image right and y image down.
The third camera axis is their cross product; absolute depth is not recovered.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrthographicFit:
    source_to_camera: np.ndarray  # columns are camera axes expressed in source axes
    pixels_per_unit: float
    median_error_px: float
    p95_error_px: float
    anisotropy: float


def fit_orthographic(source_xyz: np.ndarray, image_xy_px: np.ndarray) -> OrthographicFit | None:
    source = np.asarray(source_xyz, dtype=float)
    image = np.asarray(image_xy_px, dtype=float)
    if source.ndim != 2 or source.shape[1] != 3 or image.shape != (len(source), 2):
        raise ValueError("Expected corresponding (N,3) and (N,2) arrays")
    valid = np.isfinite(source).all(axis=1) & np.isfinite(image).all(axis=1)
    source, image = source[valid], image[valid]
    if len(source) < 4:
        return None
    x = source - source.mean(axis=0)
    y = image - image.mean(axis=0)
    singular = np.linalg.svd(x, compute_uv=False)
    if singular[0] < 1e-8 or singular[-1] / singular[0] < 0.02:
        return None
    linear = np.linalg.lstsq(x, y, rcond=None)[0]
    u, scales, vt = np.linalg.svd(linear, full_matrices=False)
    axes = u @ vt
    rotation = np.column_stack((axes, np.cross(axes[:, 0], axes[:, 1])))
    scale = float(np.mean(scales))
    residual = np.linalg.norm(x @ axes * scale - y, axis=1)
    return OrthographicFit(rotation, scale, float(np.median(residual)),
                           float(np.percentile(residual, 95)), float(scales[0] / scales[1]))


def mean_rotation(rotations: np.ndarray) -> np.ndarray:
    rotations = np.asarray(rotations, dtype=float)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not len(rotations):
        raise ValueError("Expected nonempty (T,3,3) rotations")
    u, _, vt = np.linalg.svd(np.mean(rotations, axis=0))
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def palm_basis(hand_xyz: np.ndarray) -> np.ndarray | None:
    hand = np.asarray(hand_xyz, dtype=float)
    if hand.shape != (21, 3) or not np.isfinite(hand[[0, 5, 9, 17]]).all():
        return None
    across = hand[5] - hand[17]
    forward = hand[9] - hand[0]
    if np.linalg.norm(across) < 1e-8 or np.linalg.norm(forward) < 1e-8:
        return None
    across /= np.linalg.norm(across)
    normal = np.cross(across, forward)
    if np.linalg.norm(normal) < 1e-8:
        return None
    normal /= np.linalg.norm(normal)
    forward = np.cross(normal, across)
    return np.column_stack((across, forward, normal))


def angle_degrees(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))
