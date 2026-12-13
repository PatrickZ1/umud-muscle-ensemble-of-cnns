"""Build the training data from the original challenge download.

    python build_dataset.py

Put the extracted download into ``dataset/original/`` first (see README.md). The finished data are written to ``dataset/training_data/``,
the folder to upload as a Kaggle dataset for the training notebooks. Every finished sample is also kept in ``dataset/samples/``, so the same
command continues after an interruption. This folder can be deleted at the end.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from select_samples import check_download, select_samples

HERE = Path(__file__).resolve().parent
ORIGINAL, MANUAL, SAMPLES, OUTPUT = HERE / "original", HERE / "manual", HERE / "samples", HERE / "training_data"
N_SAMPLES, N_WITH_FASCICLES = 2470, 2038


def save(path, arrays, compress=False):
    """Write an npz file under a temporary name first, so that an interruption leaves no half-written file."""
    temporary = path.with_name("unfinished.npz")
    (np.savez_compressed if compress else np.savez)(temporary, **arrays)
    os.replace(temporary, path)


def source_table(samples):
    """The sample table with file names that do not depend on this computer."""
    def name(path):
        return "" if path is None else path.relative_to(ORIGINAL if ORIGINAL in path.parents else HERE).as_posix()

    table = samples.copy()
    table["image"], table["aponeurosis_mask"] = table.image.map(name), table.aponeurosis_mask.map(name)
    table["fascicle_masks"] = [";".join(map(name, masks)) for masks in table.fascicle_masks]
    table["mirrored_masks"] = [";".join(str(flip) for flip in flips) for flips in table.mirrored_masks]
    table["annotations"] = table.annotations.map(";".join)
    return table


def build_samples(samples):
    from targets import build_sample  # needs a GPU, so it is imported after the inputs have been checked

    replaced = pd.read_csv(MANUAL / "replaced_aponeurosis_masks.csv", index_col="id").annotation
    for folder in (SAMPLES, OUTPUT / "segmentation"):
        folder.mkdir(parents=True, exist_ok=True)
    open_samples = [s for s in samples.index if not (SAMPLES / f"{s}.npz").exists()]
    for name in tqdm(open_samples, desc="training targets", initial=len(samples) - len(open_samples), total=len(samples)):
        info, direct, segmentation = build_sample(name, samples.loc[name], MANUAL / "annotations", replaced.get(name))
        save(OUTPUT / "segmentation" / f"{name}.npz", segmentation, compress=True)
        save(SAMPLES / f"{name}.npz", {"info": json.dumps(info), **direct})


def pack(names, samples=SAMPLES, output=OUTPUT):
    """Collect all samples in a few large arrays, which the training reads without loading them completely."""
    info = []
    for name in names:
        with np.load(samples / f"{name}.npz") as sample:
            info.append(json.loads(str(sample["info"])))
    info = pd.DataFrame(info).set_index("id")
    info["fascicle_row"] = np.where(info.has_fascicles, info.has_fascicles.cumsum() - 1, -1)
    n, n_fascicles = len(info), int(info.has_fascicles.sum())

    def array(name, dtype, shape):
        return np.lib.format.open_memmap(output / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)

    images, valid, edges = array("images", np.uint8, (n, 512, 512)), array("valid", np.uint8, (n, 512, 64)), array("edges", np.float32, (n, 2, 512))
    angle, kappa = array("fascicle_angle", np.uint16, (n_fascicles, 512, 512)), array("fascicle_kappa", np.float16, (n_fascicles, 512, 512))
    for i, (name, row) in enumerate(tqdm(info.fascicle_row.items(), desc="write arrays", total=n)):
        with np.load(samples / f"{name}.npz") as sample:
            images[i], valid[i], edges[i] = sample["image"], sample["valid"], sample["edges"]
            if row >= 0:
                angle[row], kappa[row] = sample["angle"], sample["kappa"]
    for a in (images, valid, edges, angle, kappa):
        a.flush()
    info.to_csv(output / "info.csv")
    return n, n_fascicles


def main():
    problems = check_download(ORIGINAL)
    if problems:
        sys.exit("The original download is missing or incomplete (see README.md):\n" + "\n".join(f"- {p}" for p in problems))
    samples = select_samples(ORIGINAL, MANUAL)
    if len(samples) != N_SAMPLES:
        sys.exit(f"{len(samples)} samples were found instead of {N_SAMPLES}. The images differ from the download that we used.")
    OUTPUT.mkdir(exist_ok=True)
    source_table(samples).to_csv(OUTPUT / "sources.csv")
    build_samples(samples)
    n, n_fascicles = pack(samples.index)
    if n_fascicles != N_WITH_FASCICLES:
        sys.exit(f"{n_fascicles} samples have fascicle labels instead of {N_WITH_FASCICLES}.")
    print(f"{n} samples, {n_fascicles} of them with fascicle labels: {OUTPUT}")


if __name__ == "__main__":
    main()
