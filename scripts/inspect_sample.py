"""Print saved landmark shapes and metadata, with schema validation."""

import argparse
import json
from pathlib import Path

from src.dataset_writer import load_sample, validate_metadata


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path, help="Path to a sample .npz file")
    args = parser.parse_args(argv)
    arrays = load_sample(args.sample)
    metadata = json.loads(args.sample.with_suffix(".json").read_text(encoding="utf-8"))
    validate_metadata(metadata)
    print(json.dumps({"metadata": metadata, "array_shapes": {key: list(value.shape) for key, value in arrays.items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
