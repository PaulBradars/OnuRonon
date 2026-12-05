
import argparse
import json
from pathlib import Path
import numpy as np


def export(input_file, output_file):
    with np.load(input_file) as data:
        times = data["timestamps_ms"].astype(float)
        times = (times - times[0]) / 1000.0

        result = {
            "times": times.tolist(),
            "arms": {}
        }

        for side in ("left", "right"):
            positions = data[f"{side}_arm_world"]
            valid = data[f"{side}_valid"]

            result["arms"][side] = [
                frame.astype(float).tolist()
                if valid[i] and np.isfinite(frame).all()
                else None
                for i, frame in enumerate(positions)
            ]

    output_file = Path(output_file)
    output_file.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_file.write_text(
        json.dumps(result),
        encoding="utf-8"
    )

    print("Saved:", output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.input, args.output)
