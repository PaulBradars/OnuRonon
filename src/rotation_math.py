"""Small NumPy rotation helpers; quaternions use VRM/glTF XYZW order."""
import numpy as np


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector / norm if np.isfinite(norm) and norm > 1e-9 else None


def pure_rotation(matrix):
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=float)[:3, :3])
    result = u @ vt
    if np.linalg.det(result) < 0:
        u[:, -1] *= -1
        result = u @ vt
    return result


def rotation_between(first, second):
    first, second = unit(first), unit(second)
    if first is None or second is None:
        raise ValueError("Degenerate direction")
    cross = np.cross(first, second)
    dot = float(np.clip(np.dot(first, second), -1, 1))
    length = float(np.linalg.norm(cross))
    if length < 1e-9:
        if dot > 0:
            return np.eye(3)
        ref = np.eye(3)[np.argmin(np.abs(first))]
        axis = unit(np.cross(first, ref))
        return 2 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]],
                     [-cross[1], cross[0], 0]])
    return np.eye(3) + skew + (skew @ skew) * ((1 - dot) / length**2)


def matrix_to_quat(matrix):
    m = pure_rotation(matrix)
    trace = float(np.trace(m))
    if trace > 0:
        s = np.sqrt(trace + 1) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                      (m[1, 0] - m[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(0, 1 + m[i, i] - m[j, j] - m[k, k])) * 2
        q = np.zeros(4)
        q[i] = s / 4
        q[j] = (m[i, j] + m[j, i]) / s
        q[k] = (m[i, k] + m[k, i]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    return q / np.linalg.norm(q)


def quat_to_matrix(quat):
    x, y, z, w = np.asarray(quat, dtype=float)
    norm = x*x + y*y + z*z + w*w
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid quaternion")
    s = 2 / norm
    return np.array([[1 - s*(y*y + z*z), s*(x*y - z*w), s*(x*z + y*w)],
                     [s*(x*y + z*w), 1 - s*(x*x + z*z), s*(y*z - x*w)],
                     [s*(x*z - y*w), s*(y*z + x*w), 1 - s*(x*x + y*y)]])


def sign_continuity(quats):
    result = np.asarray(quats).copy()
    previous = None
    for index in range(len(result)):
        if not np.isfinite(result[index]).all():
            continue
        if previous is not None and np.dot(result[index], result[previous]) < 0:
            result[index] *= -1
        previous = index
    return result


def quat_angle_degrees(first, second):
    dot = abs(float(np.dot(first, second)))
    return float(2 * np.degrees(np.arccos(np.clip(dot, -1, 1))))
