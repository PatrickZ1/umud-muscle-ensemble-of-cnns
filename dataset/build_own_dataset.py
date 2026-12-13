"""Build training data from your own images and the labels of the labelling tool.

    python build_own_dataset.py IMAGE_FOLDER LABEL_FOLDER TABLE OUTPUT_FOLDER

TABLE is a csv file with one row per image and the columns image_name, px_per_cm, roi_left, roi_top, roi_right, roi_bottom and fold (0 to 3).
Other columns are ignored. OUTPUT_FOLDER then has the format that ``training/train.py`` reads. docs/extending.md describes the requirements
and shows an example of the table.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from build_dataset import pack, save

ROI = ["roi_left", "roi_top", "roi_right", "roi_bottom"]
NUMBERS = ["px_per_cm", *ROI, "fold"]
N_FOLDS, MIN_REGION_PX = 4, 64
BATCH_SIZE = 16  # of training/train.py, which needs at least one batch


def row_problem(row, images, labels):
    """Reason why an image cannot be used, or None."""
    path, label = images / row.image_name, labels / f"{Path(row.image_name).stem}.json"
    if not path.is_file():
        return f"is not in {images}"
    if not label.is_file():
        return f"has no labels ({label})"
    values = [getattr(row, column) for column in NUMBERS]
    if not np.isfinite(values).all() or row.px_per_cm <= 0 or any(v != int(v) for v in values[1:]):
        return "needs a positive px_per_cm and whole numbers for the region of interest and the fold"
    if not 0 <= row.fold < N_FOLDS:
        return f"has the fold {row.fold:g}; allowed are 0 to {N_FOLDS - 1}"
    with Image.open(path) as image:
        (width, height), mode = image.size, image.mode
    if mode not in ("L", "RGB"):
        return f"has the pixel format {mode}; save it as 8-bit greyscale or RGB"
    if row.roi_left < 0 or row.roi_top < 0 or row.roi_right > width or row.roi_bottom > height:
        return f"has a region of interest that leaves the image ({width} x {height} px)"
    if min(row.roi_right - row.roi_left, row.roi_bottom - row.roi_top) < MIN_REGION_PX:
        return f"has a region of interest smaller than {MIN_REGION_PX} px"
    lines = json.loads(label.read_text())["aponeuroses"]
    if len(lines) != 2 or any(len(line) < 2 for line in lines):
        return "needs two labelled aponeuroses"
    return None


def read_table(path, images, labels):
    """(table, list of problems)"""
    try:
        table = pd.read_csv(path, dtype={"image_name": str})
    except (OSError, ValueError) as error:
        return pd.DataFrame(), [f"{path} cannot be read ({error})"]
    missing = [column for column in ("image_name", *NUMBERS) if column not in table.columns]
    if missing:
        return table, [f"{path} has no column {', '.join(missing)}"]
    if any(not pd.api.types.is_numeric_dtype(table[column]) for column in NUMBERS):
        return table, [f"{path}: the columns {', '.join(NUMBERS)} may only contain numbers"]
    problems = [f"{row.image_name} {problem}" for row in table.itertuples() if (problem := row_problem(row, images, labels))]
    names = table.image_name.map(lambda name: Path(name).stem)
    if names.duplicated().any():
        problems.append(f"several rows for the same name: {', '.join(sorted(set(names[names.duplicated()])))}")
    if not problems:  # every fold is used once for the validation, while the others are used for the training
        has_fascicles = pd.Series([bool(json.loads((labels / f"{name}.json").read_text())["fascicles"]) for name in names], dtype=bool)
        for fold in range(N_FOLDS):
            inside = (table.fold == fold).to_numpy()
            if not has_fascicles[inside].any():
                problems.append(f"fold {fold} has no image with labelled fascicles, which the validation needs")
            if (~inside).sum() < BATCH_SIZE:
                problems.append(f"only {(~inside).sum()} images remain for the training without fold {fold}; at least {BATCH_SIZE} are needed")
    return table, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("images", "labels", "table", "output"):
        parser.add_argument(name, type=Path)
    arguments = parser.parse_args()
    output = arguments.output
    if output.exists() and any(output.iterdir()):
        parser.error(f"{output} is not empty; choose a new folder")
    table, problems = read_table(arguments.table, arguments.images, arguments.labels)
    if problems or table.empty:
        sys.exit("These inputs have to be corrected:\n" + "\n".join(f"- {p}" for p in problems or ["the table is empty"]))

    from targets import build_sample  # needs a GPU, so it is imported after the inputs have been checked

    samples, segmentation_folder = output / "samples", output / "segmentation"
    for folder in (samples, segmentation_folder):
        folder.mkdir(parents=True)
    names = []
    for row in tqdm(table.itertuples(), desc="training targets", total=len(table)):
        name = Path(row.image_name).stem
        sample = SimpleNamespace(image=arguments.images / row.image_name, aponeurosis_mask=None, fascicle_masks=[], mirrored_masks=[], annotations=[name])
        # as for our images, the outermost pixels of the region are left out
        roi = int(row.roi_left) + 1, int(row.roi_top) + 1, int(row.roi_right) - 1, int(row.roi_bottom) - 1
        info, direct, segmentation = build_sample(name, sample, arguments.labels, None, ("own", "own", int(row.fold), roi, float(row.px_per_cm)))
        save(segmentation_folder / f"{name}.npz", segmentation, compress=True)
        save(samples / f"{name}.npz", {"info": json.dumps(info), **direct})
        names.append(name)
    n, n_fascicles = pack(names, samples, output)
    print(f"{n} samples, {n_fascicles} of them with fascicle labels: {output}\nThe folder {samples} is not needed any more.")


if __name__ == "__main__":
    main()
