import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_nonmanual_v2 import head_quaternions


def test_stationary_head_rotation_is_constant():
    matrices = np.repeat(np.eye(4)[None], 4, axis=0)
    quats, valid, jumps, reference = head_quaternions(matrices, np.ones(4, bool), np.eye(3), np.eye(3))
    assert valid.all()
    assert np.allclose(quats, [0, 0, 0, 1])
    assert np.allclose(jumps[1:], 0)
    assert np.allclose(reference, np.eye(3))


def test_missing_face_does_not_invent_head_motion():
    matrices = np.repeat(np.eye(4)[None], 3, axis=0)
    matrices[1] = np.nan
    quats, valid, _, _ = head_quaternions(matrices, np.ones(3, bool), np.eye(3), np.eye(3))
    assert valid.tolist() == [True, False, True]
    assert np.isnan(quats[1]).all()
