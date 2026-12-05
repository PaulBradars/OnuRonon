from pathlib import Path
import argparse
import numpy as np


def find_missing_runs(valid):
    """
    Return consecutive False regions as:
    [(start, end), ...]
    """
    runs = []
    start = None

    for i, value in enumerate(valid):

        if not value and start is None:
            start = i

        elif value and start is not None:
            runs.append((start, i - 1))
            start = None

    if start is not None:
        runs.append((start, len(valid) - 1))

    return runs


def interpolate_array(array, valid, max_gap=2):
    """
    Fill short missing runs using linear interpolation.

    Important:
    - Original valid mask is NOT modified.
    - Returns a separate interpolated mask.
    """

    result = array.copy()

    interpolated = np.zeros(
        len(valid),
        dtype=bool
    )

    runs = find_missing_runs(valid)

    for start, end in runs:

        gap_length = end - start + 1

        # Do not fill large gaps
        if gap_length > max_gap:
            continue

        previous_frame = start - 1
        next_frame = end + 1

        # Need valid data on BOTH sides
        if previous_frame < 0:
            continue

        if next_frame >= len(valid):
            continue

        if not valid[previous_frame]:
            continue

        if not valid[next_frame]:
            continue

        previous = result[previous_frame]
        following = result[next_frame]

        # Cannot interpolate if endpoints
        # themselves contain invalid XYZ values.
        if (
            np.isnan(previous[:, :3]).any()
            or np.isnan(following[:, :3]).any()
        ):
            continue

        number_of_steps = (
            next_frame - previous_frame
        )

        for frame in range(
            start,
            end + 1
        ):

            alpha = (
                (frame - previous_frame)
                / number_of_steps
            )

            # Interpolate XYZ.
            result[
                frame,
                :,
                :3
            ] = (
                (1.0 - alpha)
                * previous[:, :3]
                +
                alpha
                * following[:, :3]
            )

            # visibility / presence may not
            # exist for all landmark types.
            # Interpolate only when both
            # endpoints are finite.
            for column in [3, 4]:

                prev_values = previous[:, column]
                next_values = following[:, column]

                finite = (
                    np.isfinite(prev_values)
                    &
                    np.isfinite(next_values)
                )

                values = np.full(
                    len(prev_values),
                    np.nan,
                    dtype=np.float32
                )

                values[finite] = (
                    (1.0 - alpha)
                    * prev_values[finite]
                    +
                    alpha
                    * next_values[finite]
                )

                result[
                    frame,
                    :,
                    column
                ] = values

            interpolated[frame] = True

    return result, interpolated


def process_file(
    input_path,
    output_path=None,
    max_gap=2
):

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            input_path
        )

    data = np.load(input_path)

    gloss = str(
        data["gloss"]
    )

    if output_path is None:

        output_dir = (
            Path("data/cleaned_motion")
            / gloss
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        video_name = (
            input_path.stem
            .replace(
                "_landmarks",
                ""
            )
        )

        output_path = (
            output_dir
            / f"{video_name}_cleaned.npz"
        )

    else:
        output_path = Path(
            output_path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    output = {
        key: data[key]
        for key in data.files
    }

    streams = [
        (
            "pose",
            "pose_valid",
            "pose_normalized",
            "pose_world"
        ),
        (
            "left_hand",
            "left_hand_valid",
            "left_hand_normalized",
            "left_hand_world"
        ),
        (
            "right_hand",
            "right_hand_valid",
            "right_hand_normalized",
            "right_hand_world"
        )
    ]

    print()
    print("==============================")
    print("Short Gap Interpolation")
    print("==============================")
    print("Input:", input_path)
    print("Maximum gap:", max_gap)
    print()

    for (
        stream_name,
        valid_key,
        normalized_key,
        world_key
    ) in streams:

        valid = data[valid_key]

        cleaned_normalized, normalized_imputed = (
            interpolate_array(
                data[normalized_key],
                valid,
                max_gap=max_gap
            )
        )

        cleaned_world, world_imputed = (
            interpolate_array(
                data[world_key],
                valid,
                max_gap=max_gap
            )
        )

        # Use the intersection so we only say a frame
        # was fully interpolated when both coordinate
        # representations were reconstructed.
        imputed = (
            normalized_imputed
            &
            world_imputed
        )

        output[normalized_key] = (
            cleaned_normalized
        )

        output[world_key] = (
            cleaned_world
        )

        # Preserve original validity.
        output[
            f"{stream_name}_interpolated"
        ] = imputed

        # Usable means:
        # original detection OR safely interpolated.
        output[
            f"{stream_name}_usable"
        ] = (
            valid | imputed
        )

        print(
            f"{stream_name:<12} "
            f"original missing="
            f"{np.sum(~valid):<4} "
            f"interpolated="
            f"{np.sum(imputed):<4} "
            f"remaining unusable="
            f"{np.sum(~(valid | imputed))}"
        )

    output[
        "interpolation_max_gap"
    ] = np.int32(max_gap)

    np.savez_compressed(
        output_path,
        **output
    )

    print()
    print("Saved:")
    print(output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    parser.add_argument(
        "--output",
        default=None
    )

    parser.add_argument(
        "--max-gap",
        type=int,
        default=2
    )

    args = parser.parse_args()

    process_file(
        args.input,
        args.output,
        args.max_gap
    )