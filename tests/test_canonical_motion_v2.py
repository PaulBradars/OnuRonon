import numpy as np
import pytest

from scripts.assemble_canonical_motion_v2 import avatar_to_torso, finger_bend, validate


def test_finger_bend_preserves_straight_and_bent_geometry():
    hand = np.full((1, 21, 3), np.nan)
    hand[0, 5:9] = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]]
    bend = finger_bend(hand)
    assert np.isclose(bend[0, 1, 0], 0)
    assert np.isclose(bend[0, 1, 1], 90)


def test_canonical_schema_rejects_bad_timestamp():
    with pytest.raises(ValueError, match="timestamps"):
        validate({"timestamps_ms": np.array([0, 0])})


def test_avatar_to_torso_does_not_apply_torso_rotation_twice():
    mapping = np.diag([-1., 1., -1.])
    torso = np.diag([-1., -1., 1.])
    hand_to_pose = np.eye(3)
    avatar = (mapping @ torso.T @ hand_to_pose)[None]
    result = avatar_to_torso(avatar, mapping)
    assert np.allclose(result[0], torso.T @ hand_to_pose)
