import numpy as np

from scripts.extract_face_roi_v2 import face_roi


def test_face_roi_uses_pose_ears_and_stays_in_frame():
    pose = np.full((33, 5), np.nan)
    pose[0, :2] = [0.5, 0.25]
    pose[7, :2] = [0.56, 0.24]
    pose[8, :2] = [0.44, 0.24]
    x0, y0, x1, y1 = face_roi(pose, 720, 1280)
    assert 0 <= x0 < 360 < x1 <= 720
    assert 0 <= y0 < 320 < y1 <= 1280
    assert face_roi(np.full((33, 5), np.nan), 720, 1280) is None
