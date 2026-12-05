import numpy as np

from src.hand_identity import assign_hands, correct_sequence


def test_single_wrong_label_uses_pose_wrist():
    assignment, margin = assign_hands(np.array([[0.8, 0.7], [0.2, 0.7]]),
                                      [np.array([0.21, 0.7])], [0], [None, None], 0.4)
    assert assignment == (1,)
    assert margin > 0.2


def test_crossing_uses_continuity_when_pose_is_ambiguous():
    assignment, _ = assign_hands(np.array([[0.5, 0.5], [0.5, 0.5]]),
                                  [np.array([0.54, 0.5]), np.array([0.46, 0.5])],
                                  [1, 0], [np.array([0.53, 0.5]), np.array([0.47, 0.5])], 0.2)
    assert assignment == (0, 1)


def test_corrected_output_keeps_raw_arrays():
    arrays = {"timestamps_ms": np.array([0, 33]), "pose_normalized": np.full((2, 33, 5), np.nan),
              "pose_valid": np.ones(2, bool)}
    arrays["pose_normalized"][:, 11, :2] = [0.7, 0.4]
    arrays["pose_normalized"][:, 12, :2] = [0.3, 0.4]
    arrays["pose_normalized"][:, 15, :2] = [0.8, 0.7]
    arrays["pose_normalized"][:, 16, :2] = [0.2, 0.7]
    for side in ("left", "right"):
        arrays[f"{side}_hand_normalized"] = np.full((2, 21, 5), np.nan)
        arrays[f"{side}_hand_world"] = np.full((2, 21, 5), np.nan)
        arrays[f"{side}_hand_valid"] = np.zeros(2, bool)
    arrays["left_hand_normalized"][0, :, :2] = [0.8, 0.7]
    arrays["left_hand_world"][0, :, :3] = [1, 2, 3]
    arrays["left_hand_valid"][0] = True
    arrays["left_hand_normalized"][1, :, :2] = [0.2, 0.7]
    arrays["left_hand_world"][1, :, :3] = [4, 5, 6]
    arrays["left_hand_valid"][1] = True
    fixed = correct_sequence(arrays)
    assert fixed["right_hand_valid"][1]
    assert not fixed["left_hand_valid"][1]
    assert fixed["hand_identity_changed"][1]
    assert np.allclose(fixed["right_hand_world"][1, 0, :3], [4, 5, 6])
    assert np.allclose(fixed["left_hand_world_raw"][1, 0, :3], [4, 5, 6])
