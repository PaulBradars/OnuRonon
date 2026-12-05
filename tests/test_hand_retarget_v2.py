import numpy as np
from scipy.spatial.transform import Rotation

from scripts.retarget_hands_v2 import (FINGERS, fit_image_palm, retarget_frame,
                                       retarget_local_fingers)


def test_neutral_hand_produces_neutral_bones():
    hand = np.zeros((21, 3))
    hand[5] = [1, 1, 0]
    hand[17] = [-1, 1, 0]
    hand[9] = [0, 2, 0]
    for *_, start in FINGERS.values():
        for step in range(1, 4):
            hand[start + step] = hand[start] + [step, 0, 0]
    rig = {"palm_rest_basis": np.eye(3), "hand_rest_rotation": np.eye(3),
           "upper_parent_rest_rotation": np.eye(3),
           "bones": {f"left{suffix}": {"rotation": np.eye(3), "direction": np.array([1., 0, 0])}
                     for names in FINGERS.values() for suffix in names[:3]}}
    output, error = retarget_frame(hand, np.eye(3), np.eye(3),
                                   np.array([0., 0, 0, 1]), np.array([0., 0, 0, 1]), rig, "left")
    assert len(output) == 16
    assert error < 1e-5
    assert all(np.allclose(quat, [0, 0, 0, 1]) for quat in output.values())


def test_local_finger_shape_is_independent_of_global_hand_rotation():
    hand = np.zeros((21, 3))
    hand[5], hand[9], hand[17] = [1, 1, 0], [0, 2, 0], [-1, 1, 0]
    for *_, start in FINGERS.values():
        for step in range(1, 4):
            hand[start + step] = hand[start] + [step, 0, 0]
    rig = {"palm_rest_basis": np.eye(3), "hand_rest_rotation": np.eye(3),
           "upper_parent_rest_rotation": np.eye(3),
           "bones": {f"left{suffix}": {"rotation": np.eye(3), "direction": np.array([1., 0, 0])}
                     for names in FINGERS.values() for suffix in names[:3]}}
    quat = np.array([0., 0, 0, 1])
    base, _ = retarget_local_fingers(hand, quat, quat, rig, "left")
    rotated = hand @ np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]).T
    turned, _ = retarget_local_fingers(rotated, quat, quat, rig, "left")
    assert "leftHand" not in base
    assert all(np.allclose(base[name], turned[name]) for name in base)


def test_image_palm_fit_recovers_foreshortened_palm_roots():
    rest = np.array([[0.03, 0.05, 0], [0, 0.065, 0], [-0.03, 0.05, 0]])
    actual = Rotation.from_euler("xyz", [65, 20, -15], degrees=True).as_matrix()
    camera_to_avatar = np.diag([1., -1., -1.])
    pose_image = np.zeros((33, 2))
    pose_image[11] = [100, 100]
    pose_image[12] = [300, 100]
    hand_image = np.zeros((21, 2))
    hand_image[[5, 9, 17]] = rest @ actual.T @ camera_to_avatar[:, :2] * 1000
    rig = {"palm_rest_vectors": rest, "palm_rest_basis": np.eye(3)}
    fitted = fit_image_palm(hand_image, pose_image, 0.2, camera_to_avatar, rig)
    assert fitted is not None
    _, rotation, _ = fitted
    projected = rest @ rotation.T @ camera_to_avatar[:, :2]
    assert np.allclose(projected, hand_image[[5, 9, 17]] / 1000, atol=0.002)
