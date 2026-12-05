import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_motion_v2 import body_frames, hand_local, short_gap, solve_arm, verify_existing


def test_torso_frame_is_orthonormal_and_uses_fixed_scale():
    pose = np.zeros((2, 33, 3), float)
    pose[:, 11] = [-0.2, 1, 0]
    pose[:, 12] = [0.2, 1, 0]
    pose[:, 23] = [-0.15, 0, 0]
    pose[:, 24] = [0.15, 0, 0]
    pose[1] += [2, 3, 4]
    origin, basis, scale = body_frames(pose)
    assert np.allclose(scale, 0.4)
    assert np.allclose(basis @ basis.transpose(0, 2, 1), np.eye(3))
    assert np.allclose((pose[:, 11] - origin) @ basis[0] / scale, [-0.5, 0, 0])


def test_short_gap_uses_timestamps_and_leaves_long_gaps_missing():
    points = np.array([[0., 0, 0], [np.nan] * 3, [10., 0, 0]])
    filled, estimated = short_gap(points, np.array([True, False, True]), 1, np.array([0, 1, 10]))
    assert np.isclose(filled[1, 0], 1)
    assert estimated.tolist() == [False, True, False]
    untouched, estimated = short_gap(points, np.array([True, False, True]), 0)
    assert np.isnan(untouched[1]).all() and not estimated.any()


def test_ik_preserves_wrist_and_lengths():
    shoulder = np.array([0., 0, 0])
    wrist = np.array([0.25, 0.1, 0])
    elbow = np.array([0.1, 0.2, 0])
    arm, pole, clip = solve_arm(shoulder, wrist, elbow, 0.24, 0.26)
    assert np.allclose(arm[2], wrist)
    assert np.isclose(np.linalg.norm(arm[1] - arm[0]), 0.24)
    assert np.isclose(np.linalg.norm(arm[2] - arm[1]), 0.26)
    assert np.isclose(clip, 0)
    assert np.isfinite(pole).all()


def test_ik_marks_unreachable_target_without_hidden_shift():
    arm, _, clip = solve_arm(np.zeros(3), np.array([1., 0, 0]),
                             np.array([0.1, 0.2, 0]), 0.2, 0.3)
    assert clip > 0.49
    assert np.isclose(np.linalg.norm(arm[2]), 0.5, atol=1e-5)


def test_hand_world_is_kept_local():
    hand = np.zeros((1, 21, 5), float)
    hand[0, :, :3] = [3, 4, 5]
    hand[0, 8, :3] = [3.1, 4.2, 5.3]
    local = hand_local(hand)
    assert np.allclose(local[0, 0], 0)
    assert np.allclose(local[0, 8], [0.1, 0.2, 0.3])


def test_repeat_output_is_verified_and_mismatch_rejected(tmp_path):
    path = tmp_path / "motion.npz"
    values = {"point": np.array([[1.0, np.nan]], np.float32),
              "version": np.array("2.0")}
    np.savez_compressed(path, **values)
    verify_existing(path, values)
    changed = {**values, "point": np.array([[2.0, np.nan]], np.float32)}
    import pytest
    with pytest.raises(ValueError, match="differs at point"):
        verify_existing(path, changed)
