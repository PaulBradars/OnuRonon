import numpy as np
from scipy.spatial.transform import Rotation

from scripts.stabilize_hands_v5 import repair_jumps, smooth_holds
from src.rotation_math import quat_angle_degrees


def turns(degrees):
    angles = np.deg2rad(degrees)
    return Rotation.from_rotvec(np.column_stack([np.zeros(len(angles)), np.zeros(len(angles)), angles])).as_quat().astype(np.float32)


def test_short_palm_flip_is_repaired():
    values = turns([0, 2, 4, 176, 5, 7, 8])
    fixed, mask = repair_jumps(values, np.ones(len(values), bool))
    assert mask[3]
    assert all(quat_angle_degrees(fixed[i - 1], fixed[i]) < 60 for i in range(1, len(values)))


def test_jump_at_tracking_gap_uses_last_reliable_orientation():
    values = turns([0, 2, 170, 0, 0])
    valid = np.array([True, True, True, False, False])
    fixed, mask = repair_jumps(values, valid)
    assert mask[2]
    assert quat_angle_degrees(fixed[1], fixed[2]) < 1


def test_hold_smoothing_leaves_active_frames_alone():
    values = turns([0, 2, -2, 2, -2, 2, 20, 40, 60])
    hold = np.array([True] * 6 + [False] * 3)
    fixed, mask = smooth_holds(values, hold, 2)
    assert quat_angle_degrees(fixed[3], values[3]) > 0.5
    assert not mask[6:].any()
    assert np.array_equal(fixed[6:], values[6:])
