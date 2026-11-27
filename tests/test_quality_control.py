import numpy as np

from src.quality_control import jump_flags
from src.temporal_tracking import interpolate_short_gaps


def test_jump_and_short_gap_interpolation():
    xyz = np.full((5, 1, 3), np.nan, np.float32)
    xyz[0, 0] = [0, 0, 0]
    xyz[2, 0] = [0.2, 0, 0]
    xyz[4, 0] = [0.9, 0, 0]
    valid = np.isfinite(xyz[:, :, 0])
    interpolated, filled = interpolate_short_gaps(xyz, valid, max_gap=1)
    assert filled[:, 0].tolist() == [False, True, False, True, False]
    assert interpolated[1, 0, 0] == np.float32(0.1)
    assert np.isnan(xyz[1, 0, 0])
    assert not jump_flags(xyz, valid, 0.25).any()
    xyz[3, 0] = [0.8, 0, 0]
    valid[3, 0] = True
    assert jump_flags(xyz, valid, 0.25)[3]
