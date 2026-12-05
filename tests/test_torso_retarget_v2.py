import numpy as np

from scripts.retarget_torso_v2 import retarget_frame
from src.rotation_math import quat_to_matrix


def test_chest_rotation_moves_arm_targets_and_compensates_head():
    theta = np.deg2rad(30)
    delta = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0],
                      [-np.sin(theta), 0, np.cos(theta)]])
    rig = {"chest_parent_rest_world": np.eye(3), "chest_rest_world": np.eye(3),
           "head_parent_rest_world": np.eye(3), "chest_rest_position": np.zeros(3)}
    arm = np.array([[1., 0, 0], [1., 1, 0], [2., 1, 0]])
    chest, head, arms = retarget_frame(delta, np.array([0., 0, 0, 1]), {"left": arm}, rig)
    assert np.allclose(quat_to_matrix(chest), delta)
    assert np.allclose(arms["left"], arm @ delta.T)
    assert np.allclose(quat_to_matrix(chest) @ quat_to_matrix(head), np.eye(3))
