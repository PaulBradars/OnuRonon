from pathlib import Path
import argparse
import csv


INTEGER_FIELDS = [
    "preparation_start",
    "stroke_start",
    "hold_start",
    "hold_end",
    "stroke_end",
    "release_end",
]


def parse_optional_int(value):
    value = value.strip()

    if value == "":
        return None

    return int(value)


def validate_row(row, row_number):
    errors = []

    try:
        total_frames = int(row["total_frames"])
    except ValueError:
        return [f"Row {row_number}: invalid total_frames"]

    values = {}

    for field in INTEGER_FIELDS:
        try:
            values[field] = parse_optional_int(
                row[field]
            )
        except ValueError:
            errors.append(
                f"Row {row_number}: "
                f"{field} must be an integer"
            )

    # Stop further checks if conversion failed
    if errors:
        return errors

    # -----------------------------
    # Check frame ranges
    # -----------------------------

    for field, value in values.items():

        if value is None:
            continue

        if value < 0:
            errors.append(
                f"Row {row_number}: "
                f"{field} cannot be negative"
            )

        if value >= total_frames:
            errors.append(
                f"Row {row_number}: "
                f"{field}={value} is outside "
                f"0-{total_frames - 1}"
            )

    prep = values["preparation_start"]
    stroke_start = values["stroke_start"]
    stroke_end = values["stroke_end"]
    release_end = values["release_end"]

    hold_start = values["hold_start"]
    hold_end = values["hold_end"]

    # -----------------------------
    # Basic phase ordering
    # -----------------------------

    if (
        prep is not None
        and stroke_start is not None
        and prep > stroke_start
    ):
        errors.append(
            f"Row {row_number}: "
            "preparation_start occurs after stroke_start"
        )

    if (
        stroke_start is not None
        and stroke_end is not None
        and stroke_start > stroke_end
    ):
        errors.append(
            f"Row {row_number}: "
            "stroke_start occurs after stroke_end"
        )

    if (
        stroke_end is not None
        and release_end is not None
        and stroke_end > release_end
    ):
        errors.append(
            f"Row {row_number}: "
            "stroke_end occurs after release_end"
        )

    # -----------------------------
    # Hold validation
    # -----------------------------

    if (
        hold_start is None
        and hold_end is not None
    ):
        errors.append(
            f"Row {row_number}: "
            "hold_end exists but hold_start is empty"
        )

    if (
        hold_start is not None
        and hold_end is None
    ):
        errors.append(
            f"Row {row_number}: "
            "hold_start exists but hold_end is empty"
        )

    if (
        hold_start is not None
        and hold_end is not None
        and hold_start > hold_end
    ):
        errors.append(
            f"Row {row_number}: "
            "hold_start occurs after hold_end"
        )

    if (
        hold_start is not None
        and stroke_start is not None
        and hold_start < stroke_start
    ):
        errors.append(
            f"Row {row_number}: "
            "hold begins before stroke"
        )

    if (
        hold_end is not None
        and release_end is not None
        and hold_end > release_end
    ):
        errors.append(
            f"Row {row_number}: "
            "hold ends after release"
        )

    return errors


def validate_file(csv_path):

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    all_errors = []

    annotated = 0
    unannotated = 0

    with open(
        csv_path,
        "r",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row_number, row in enumerate(
            reader,
            start=2
        ):

            # Consider it annotated if
            # preparation or stroke exists
            if (
                row["preparation_start"].strip() == ""
                and
                row["stroke_start"].strip() == ""
            ):
                unannotated += 1
                continue

            annotated += 1

            errors = validate_row(
                row,
                row_number
            )

            all_errors.extend(errors)

    print()
    print("Phase Annotation Validation")
    print("===========================")

    print("Annotated videos:", annotated)
    print("Not yet annotated:", unannotated)

    print()

    if all_errors:

        print("Errors found:")
        print()

        for error in all_errors:
            print("-", error)

        print()
        print("STATUS: INVALID")

    else:

        print("No annotation errors found.")
        print("STATUS: VALID")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        required=True
    )

    args = parser.parse_args()

    validate_file(
        args.input
    )