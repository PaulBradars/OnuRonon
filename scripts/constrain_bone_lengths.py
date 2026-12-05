from pathlib import Path
import argparse
import numpy as np

BONES = {
    "left_forearm": (13, 15),
    "right_forearm": (14, 16),
}

def constrain_forearms(pose, valid):
    corrected = pose.copy()
    lengths = {}

    for name, (elbow_id, wrist_id) in BONES.items():

        vectors = (
            pose[:, wrist_id, :]
            - pose[:, elbow_id, :]
        )

        distances = np.linalg.norm(
            vectors, axis=1
        )

        usable = (
            valid
            & np.isfinite(distances)
            & (distances > 1e-8)
        )

        if not usable.any():
            raise ValueError(
                f"No valid measurements for {name}"
            )

        target_length = float(
            np.median(distances[usable])
        )

        lengths[name] = target_length

        for frame in np.where(usable)[0]:
            direction = (
                vectors[frame] / distances[frame]
            )

            corrected[frame, wrist_id, :] = (
                corrected[frame, elbow_id, :]
                + direction * target_length
            )

    return corrected, lengths


def main(input_path):
    input_path = Path(input_path)
    data = np.load(input_path)

    pose = data["pose_body_canonical"]
    valid = data["pose_canonical_valid"]

    corrected, lengths = constrain_forearms(
        pose, valid
    )

    gloss = str(data["gloss"])

    output_dir = (
        Path("data/processed/constrained_motion")
        / gloss
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    video_name = input_path.stem.replace(
        "_canonical_motion", ""
    )

    output_path = (
        output_dir
        / f"{video_name}_constrained.npz"
    )

    output = {
        key: data[key]
        for key in data.files
    }

    # Preserve original pose.
    output["pose_body_constrained"] = corrected

    # Make wrist anchors agree with
    # the constrained body pose.
    output["left_wrist_body_constrained"] = (
        corrected[:, 15, :]
    )
    output["right_wrist_body_constrained"] = (
        corrected[:, 16, :]
    )

    output["left_forearm_target_length"] = (
        np.float32(lengths["left_forearm"])
    )
    output["right_forearm_target_length"] = (
        np.float32(lengths["right_forearm"])
    )

    np.savez_compressed(
        output_path, **output
    )

    print("\nForearm constraint complete")
    print("---------------------------")
    print(
        "Left target length:",
        round(lengths["left_forearm"], 4)
    )
    print(
        "Right target length:",
        round(lengths["right_forearm"], 4)
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    main(args.input)