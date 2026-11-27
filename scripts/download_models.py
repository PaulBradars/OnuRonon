"""Download official MediaPipe Tasks model bundles. Files are kept outside Git."""

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

MODELS = {
    "pose_landmarker_full.task": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task", "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"),
    "hand_landmarker.task": ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "face_landmarker.task": ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--face", action="store_true", help="Also download the optional face model")
    parser.add_argument("--force", action="store_true", help="Replace a model that differs from the pinned version")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (url, expected_sha) in MODELS.items():
        if name.startswith("face") and not args.face:
            continue
        target = args.output / name
        if target.exists() and target.stat().st_size:
            if digest(target) != expected_sha and not args.force:
                raise ValueError(f"Existing model has unexpected SHA-256: {target}")
            if digest(target) == expected_sha:
                print(f"Using {target}")
                continue
        temporary = target.with_suffix(".download")
        try:
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, temporary)
            if temporary.stat().st_size == 0:
                raise ValueError("Empty model download")
            if digest(temporary) != expected_sha:
                raise ValueError(f"Downloaded model has unexpected SHA-256: {name}")
            os.replace(temporary, target)
            print(f"Saved {target} ({target.stat().st_size} bytes; SHA-256 {expected_sha})")
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
