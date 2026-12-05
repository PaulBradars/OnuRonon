import numpy as np

from scripts.import_exmr_preview import (BODY, CAMERA_TO_AVATAR, FINGER_BASE_INDEX,
                                         FINGER_START, TIP_INDEX, inspect_avatar, retarget)


def test_exmr_joints_drive_complete_vrm_tracks():
    avatar = "assets/avatar/avatar.vrm"
    rig = inspect_avatar(avatar)
    joints = np.zeros((3, 76, 3), dtype=np.float32)
    names = [f"joint_{i}" for i in range(76)]
    for side, body_names in BODY.items():
        indices = [16, 18, 20] if side == "left" else [17, 19, 21]
        for index, name in zip(indices, body_names):
            names[index] = name
        shoulder = rig[side]["rest_upper_position"]
        elbow = shoulder + rig[side]["rest_upper_direction"] * rig[side]["upper_length"]
        wrist = elbow + rig[side]["rest_forearm_direction"] * rig[side]["forearm_length"]
        for index, point in zip(indices, (shoulder, elbow, wrist)):
            joints[:, index] = point @ CAMERA_TO_AVATAR.T
        for finger, start in FINGER_START.items():
            across = {"thumb": -0.04, "index": -0.02, "middle": 0.0,
                      "ring": 0.02, "pinky": 0.04}[finger]
            for segment in range(3):
                point = wrist + np.array([across, 0.03 + segment * 0.02, 0.0])
                joints[:, FINGER_BASE_INDEX[side][finger] + segment] = point @ CAMERA_TO_AVATAR.T
            tip = wrist + np.array([across, 0.09, 0.0])
            joints[:, TIP_INDEX[side][finger]] = tip @ CAMERA_TO_AVATAR.T
    motion, debug = retarget(joints, names, 30.0, avatar)
    assert motion["status"] == "exmr_v6_retarget_candidate"
    assert len(motion["tracks"]) == 36
    assert all(frame is not None for track in motion["tracks"].values() for frame in track)
    assert all(debug["hand_orientation_valid"][side] for side in BODY)
