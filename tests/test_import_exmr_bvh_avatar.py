import numpy as np

from scripts.import_exmr_bvh_avatar import parse_bvh, rotation_tracks, root_positions


def test_bvh_rotation_order_and_root_translation(tmp_path):
    file = tmp_path / "tiny.bvh"
    file.write_text("""HIERARCHY
ROOT pelvis
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Yrotation Zrotation Xrotation
  JOINT left_hip
  {
    OFFSET 100 0 0
    CHANNELS 3 Xrotation Yrotation Zrotation
  }
}
MOTION
Frames: 2
Frame Time: 0.0333
0 0 0 0 0 0 0 0 0
100 0 0 90 0 0 0 0 0
""", encoding="utf-8")
    nodes, order, values, frame_time = parse_bvh(file)
    rotations = rotation_tracks(nodes, order, values)
    assert order == ["pelvis", "left_hip"]
    assert frame_time == 0.0333
    assert np.allclose(root_positions(nodes, values)[1], [1, 0, 0])
    assert np.allclose(rotations["left_hip"][1] @ [0, 0, 1], [1, 0, 0], atol=1e-6)
