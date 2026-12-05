
from pathlib import Path
import argparse
import numpy as np
def savgol_filter(values, window_length=5, polyorder=2, mode="interp"):
    """
    NumPy-only Savitzky-Golay smoothing.

    Fits a local polynomial at each sample and evaluates
    it at the center. Uses asymmetric windows at boundaries.
    """
    if mode != "interp":
        raise ValueError("Only mode='interp' is supported")

    values = np.asarray(values, dtype=np.float64)
    n = len(values)

    if window_length > n:
        raise ValueError("Window larger than signal")

    if window_length % 2 == 0:
        raise ValueError("Window must be odd")

    if polyorder >= window_length:
        raise ValueError("Polynomial order must be less than window")

    half = window_length // 2
    output = np.empty(n, dtype=np.float64)

    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)

        # Shift the window at the boundaries.
        if end - start < window_length:
            if start == 0:
                end = window_length
            else:
                start = n - window_length

        positions = np.arange(start, end) - i
        samples = values[start:end]

        coefficients = np.polynomial.polynomial.polyfit(
            positions,
            samples,
            deg=polyorder
        )

        output[i] = coefficients[0]

    return output

UPPER_ARM_LENGTH = 0.2404
FOREARM_LENGTH = 0.2642


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        return None
    return vector / length


def smooth_arm(arm, valid, window=5):
    """
    Input: T x 3 x 3
    Joints: shoulder, elbow, wrist

    Smooth valid consecutive segments only.
    Preserve the original shoulder positions.
    Restore fixed arm lengths afterwards.
    """

    result = arm.copy()
    usable = valid & np.isfinite(arm).all(axis=(1, 2))

    # Smooth contiguous valid segments,
    # never across invalid frames.
    indices = np.flatnonzero(usable)

    if len(indices) == 0:
        return result

    breaks = np.where(np.diff(indices) > 1)[0] + 1
    segments = np.split(indices, breaks)

    for segment in segments:
        length = len(segment)

        size = min(window, length)
        if size % 2 == 0:
            size -= 1

        if size < 3:
            continue

        # Smooth elbow and wrist trajectories
        for joint in (1, 2):
            for axis in range(3):
                result[segment, joint, axis] = (
                    savgol_filter(
                        arm[segment, joint, axis],
                        window_length=size,
                        polyorder=2,
                        mode="interp",
                    )
                )

        # Reconstruct fixed-length segments
        for frame in segment:
            shoulder = arm[frame, 0]

            upper = unit(
                result[frame, 1] - shoulder
            )
            lower = unit(
                result[frame, 2] - result[frame, 1]
            )

            if upper is None or lower is None:
                result[frame] = arm[frame]
                continue

            elbow = (
                shoulder + upper * UPPER_ARM_LENGTH
            )

            wrist = (
                elbow + lower * FOREARM_LENGTH
            )

            result[frame, 0] = shoulder
            result[frame, 1] = elbow
            result[frame, 2] = wrist

    return result


def main(input_path, output_path, window):
    with np.load(input_path) as data:
        output = {
            key: data[key].copy()
            for key in data.files
        }

    for side in ("left", "right"):
        key = f"{side}_arm_world"

        original = output[key]

        stabilized = smooth_arm(
            original,
            output[f"{side}_valid"],
            window=window
        )

        output[key] = stabilized

        displacement = np.linalg.norm(
            stabilized[:, 2] - original[:, 2],
            axis=1
        )

        displacement = displacement[
            np.isfinite(displacement)
        ]

        print(f"\n{side.upper()} WRIST CHANGE")

        if len(displacement):
            print(
                "Mean displacement:",
                round(float(np.mean(displacement)), 5)
            )
            print(
                "Max displacement:",
                round(float(np.max(displacement)), 5)
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(output_path, **output)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=5)

    args = parser.parse_args()

    if args.window < 3 or args.window % 2 == 0:
        parser.error("--window must be odd and at least 3")

    main(args.input, args.output, args.window)
