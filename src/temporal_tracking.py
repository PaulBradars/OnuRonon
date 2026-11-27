"""Diagnostic-only short-gap interpolation; source observations stay unchanged."""

import numpy as np


def interpolate_short_gaps(xyz: np.ndarray, valid: np.ndarray, max_gap: int = 2):
    if max_gap < 0 or xyz.shape[:2] != valid.shape:
        raise ValueError("Invalid gap size or mask shape")
    result = xyz.copy()
    filled = np.zeros_like(valid, dtype=bool)
    for landmark in range(valid.shape[1]):
        known = np.flatnonzero(valid[:, landmark])
        for before, after in zip(known[:-1], known[1:]):
            gap = after - before - 1
            if 0 < gap <= max_gap:
                for index in range(before + 1, after):
                    alpha = (index - before) / (after - before)
                    result[index, landmark] = (1 - alpha) * xyz[before, landmark] + alpha * xyz[after, landmark]
                    filled[index, landmark] = True
    return result, filled
