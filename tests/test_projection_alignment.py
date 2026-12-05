import numpy as np

from src.projection_alignment import angle_degrees, fit_orthographic, mean_rotation, palm_basis
from scripts.build_hand_orientation_v2 import hand_to_avatar_rotation


def test_exact_orthographic_rotation_and_scale():
    rng = np.random.default_rng(4)
    source = rng.normal(size=(30, 3))
    theta = np.deg2rad(25)
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                         [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    image = source @ rotation[:, :2] * 70 + [300, 200]
    fit = fit_orthographic(source, image)
    assert fit is not None
    assert angle_degrees(fit.source_to_camera, rotation) < 1e-5
    assert np.isclose(fit.pixels_per_unit, 70)
    assert fit.p95_error_px < 1e-10


def test_fit_rejects_missing_or_degenerate_geometry():
    assert fit_orthographic(np.zeros((3, 3)), np.zeros((3, 2))) is None
    assert fit_orthographic(np.zeros((20, 3)), np.zeros((20, 2))) is None


def test_palm_basis_is_proper_and_mean_rotation():
    hand = np.zeros((21, 3))
    hand[5] = [1, 1, 0]
    hand[17] = [-1, 1, 0]
    hand[9] = [0, 2, 0]
    basis = palm_basis(hand)
    assert basis is not None
    assert np.allclose(basis.T @ basis, np.eye(3))
    assert np.isclose(np.linalg.det(basis), 1)
    assert np.allclose(mean_rotation(np.stack([basis, basis])), basis)


def test_hand_mapping_passes_through_pose_torso_frame():
    mapping = np.diag([-1., 1., -1.])
    torso_basis = np.diag([-1., -1., 1.])
    pose_to_camera = np.eye(3)
    hand_to_camera = np.eye(3)
    result = hand_to_avatar_rotation(mapping, torso_basis, pose_to_camera, hand_to_camera)
    assert np.allclose(result, mapping @ torso_basis.T)
    assert not np.allclose(result, mapping)
