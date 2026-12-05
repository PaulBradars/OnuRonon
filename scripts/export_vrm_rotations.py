
from pathlib import Path
import argparse
import json
import numpy as np


BONES = {
    "leftUpperArm": "left_upper_arm_local_quat",
    "leftLowerArm": "left_lower_arm_local_quat",
    "rightUpperArm": "right_upper_arm_local_quat",
    "rightLowerArm": "right_lower_arm_local_quat",
}


def main(input_path, output_path):
    with np.load(input_path) as data:
        timestamps = data["timestamps_ms"].astype(float)

        tracks = {}

        for bone, key in BONES.items():
            values = data[key].astype(float)

            # Preserve missing-frame information as null.
            frames = []

            for quaternion in values:
                if np.isfinite(quaternion).all():
                    frames.append(quaternion.tolist())
                else:
                    frames.append(None)

            tracks[bone] = frames

    result = {
        "format": "vrm_raw_local_quaternions_v1",
        "status": "experimental_unverified",
        "times": (
            (timestamps - timestamps[0]) / 1000.0
        ).tolist(),
        "tracks": tracks,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(result),
        encoding="utf-8"
    )

    print("Frames:", len(result["times"]))
    print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()
    main(args.input, args.output)
