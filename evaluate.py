"""Compare predictions with reference measurements.

    python evaluate.py PREDICTIONS REFERENCE [--groups output/image_info.csv]

Both files are tables with the columns image_id, pa_deg, fl_mm and mt_mm, like ``output/predictions.csv``. Only images that occur in both
files are compared. With ``--groups``, the errors are also listed for every device group; the table needs the columns image_name and group.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "inference"))

import numpy as np
import pandas as pd

from ensemble import read_measurements, score_distance
from settings import VARIABLES


def errors_of(predictions, reference):
    """One row per variable: number of images, mean absolute error, mean error (bias), standard deviation of the error, correlation."""
    rows = {}
    for variable in VARIABLES:
        a, b = predictions[variable], reference[variable]
        a, b = a[a.notna() & b.notna()], b[a.notna() & b.notna()]
        difference = a - b
        spread = len(a) > 1 and a.std() > 0 and b.std() > 0
        rows[variable] = dict(images=len(a), mean_absolute_error=difference.abs().mean(), mean_error=difference.mean(), standard_deviation=difference.std(),
                              correlation=np.corrcoef(a, b)[0, 1] if spread else np.nan)
    return pd.DataFrame(rows).T.astype({"images": int})


def score(predictions, reference):
    """(challenge score, number of images with all values)"""
    complete = predictions.notna().all(axis=1) & reference.notna().all(axis=1)
    return (score_distance(predictions[complete].to_numpy(), reference[complete].to_numpy()) if complete.any() else np.nan), int(complete.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("predictions", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--groups", type=Path, metavar="FILE", help="table with the device group of every image")
    arguments = parser.parse_args()
    try:
        predictions, reference = read_measurements(arguments.predictions), read_measurements(arguments.reference)
        groups = pd.read_csv(arguments.groups, dtype=str).set_index("image_name").group if arguments.groups else None
    except (OSError, ValueError, KeyError, AttributeError) as error:
        sys.exit(f"The tables cannot be used: {error}")
    names = predictions.index.intersection(reference.index)
    if names.empty:
        sys.exit("The two files have no image in common.")
    for title, table in (("the predictions", predictions), ("the reference", reference)):
        if len(table) > len(names):
            print(f"{len(table) - len(names)} images occur only in {title}.")
    predictions, reference = predictions.loc[names], reference.loc[names]
    value, n = score(predictions, reference)
    print(f"Score of the challenge: {value:.5f} ({n} images; lower is better)\n\n{errors_of(predictions, reference).round(3).to_string()}")
    if groups is not None:
        for group, members in names.groupby(groups.reindex(names).fillna("no group")).items():
            value, n = score(predictions.loc[members], reference.loc[members])
            print(f"\nGroup {group}: score {value:.5f} ({n} images)\n{errors_of(predictions.loc[members], reference.loc[members]).round(3).to_string()}")


if __name__ == "__main__":
    main()
