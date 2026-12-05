import numpy as np

from src.rotation_math import matrix_to_quat, quat_angle_degrees, quat_to_matrix, rotation_between, sign_continuity


def test_rotation_between_and_quaternion_round_trip():
    a = np.array([1., 0, 0])
    b = np.array([0., 1, 0])
    matrix = rotation_between(a, b)
    assert np.allclose(matrix @ a, b)
    assert np.allclose(quat_to_matrix(matrix_to_quat(matrix)), matrix)
    assert np.allclose(rotation_between(a, -a) @ a, -a)


def test_quaternion_sign_continuity_and_angle():
    q = matrix_to_quat(rotation_between([1, 0, 0], [0, 1, 0]))
    track = sign_continuity(np.array([q, -q, [np.nan] * 4, q]))
    assert np.dot(track[0], track[1]) > 0
    assert np.dot(track[1], track[3]) > 0
    assert np.isclose(quat_angle_degrees(q, -q), 0)
