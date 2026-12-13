"""First step of the build: which images of the download form a training sample, and which labels belong to it.

The download contains an aponeurosis set and a fascicle set. Each has its own file numbers, but many images occur in both sets or several
times in the fascicle set, partly mirrored. This step

1. leaves out the files listed in ``manual/excluded_images.csv``,
2. finds fascicle images that are mirrored copies of an aponeurosis image and marks them to be flipped back,
3. joins all files that show the same image into one sample,
4. replaces masks by the corrected versions in ``manual/`` and adds the annotation files.

The download itself is not changed. The result is a table with one row per sample.
"""

import functools
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

FOLDERS = {"aponeurosis_images": "apo_imgs_v1/apo_images_new_model_v1", "aponeurosis_masks": "apo_masks_v1/apo_masks_new_model_v1",
           "fascicle_images": "fasc_imgs_v1/fasc_images_new_model_v1", "fascicle_masks": "fasc_masks_v1/fasc_masks_new_model_v1"}
FILE_COUNTS = {"aponeurosis_images": 1048, "aponeurosis_masks": 1048, "fascicle_images": 2761, "fascicle_masks": 2761}

# Two files show the same image if the mean absolute difference of their grey values is at most 0.7. Copies that were only saved again
# differ by up to 0.65, consecutive frames of a video by at least 0.75.
MAX_DIFFERENCE = 0.7
# Comparing all pixels of all pairs is slow. A random selection of pixels gives an estimate with a standard deviation of about 0.4;
# only pairs with an estimate below MAX_DIFFERENCE + ESTIMATE_MARGIN are compared exactly.
N_PIXELS, ESTIMATE_MARGIN = 16384, 2.0


@functools.lru_cache(maxsize=32)
def _grey(path, mirrored):
    with Image.open(path) as image:
        grey = np.asarray(image.convert("L"))
    return grey[:, ::-1] if mirrored else grey


class ImageComparison:
    """Finds the files of a set that show a given image."""

    def __init__(self, paths, name):
        self.mirrored = dict.fromkeys(paths, False)
        self.pixels, self.paths, samples = {}, {}, {}  # per image shape: compared pixels, files, grey values of these pixels
        random = np.random.default_rng(0)
        for path in tqdm(paths, desc=f"read {name}"):
            grey = _grey(path, False)
            if grey.shape not in self.pixels:
                self.pixels[grey.shape] = random.choice(grey.size, min(N_PIXELS, grey.size), replace=False)
            self.paths.setdefault(grey.shape, []).append(path)
            samples.setdefault(grey.shape, []).append(grey.reshape(-1)[self.pixels[grey.shape]])
        self.samples = {shape: np.stack(rows).astype(np.int16) for shape, rows in samples.items()}

    def mirror(self, path):
        """Use the mirrored version of a file from now on."""
        self.mirrored[path] = True
        grey = _grey(path, True)
        self.samples[grey.shape][self.paths[grey.shape].index(path)] = grey.reshape(-1)[self.pixels[grey.shape]]

    def find(self, grey, allowed):
        """Files of the set ``allowed`` that show the image ``grey``, in the order of their names."""
        if grey.shape not in self.paths:
            return []
        estimate = np.abs(self.samples[grey.shape] - grey.reshape(-1)[self.pixels[grey.shape]].astype(np.int16)).mean(1)
        near = [p for p, e in zip(self.paths[grey.shape], estimate) if e <= MAX_DIFFERENCE + ESTIMATE_MARGIN and p in allowed]
        return [p for p in near if np.abs(_grey(p, self.mirrored[p]).astype(np.int16) - grey).mean() <= MAX_DIFFERENCE]


def check_download(original: Path):
    """Problems of the download folder as a list of sentences."""
    problems = []
    for name, folder in FOLDERS.items():
        n = len(list((original / folder).glob("*.tif")))
        if n != FILE_COUNTS[name]:
            problems.append(f"{original / folder}: {n} tif files instead of {FILE_COUNTS[name]}")
    return problems


def select_samples(original: Path, manual: Path) -> pd.DataFrame:
    """Table of all samples, index = id. Ids start with ``a`` for images of the aponeurosis set and with ``f`` for all others, followed by the
    number of the first file. Columns: image, aponeurosis_mask, fascicle_masks, mirrored_masks (whether each fascicle mask has to be
    flipped), annotations (annotation files of the sample)."""
    excluded = pd.read_csv(manual / "excluded_images.csv").groupby("set").file.agg(set)
    aponeurosis = sorted((original / FOLDERS["aponeurosis_images"]).glob("*.tif"))
    fascicle = [p for p in sorted((original / FOLDERS["fascicle_images"]).glob("*.tif")) if p.name not in excluded["fascicle"]]
    comparison = ImageComparison(fascicle, "fascicle images")

    # An excluded aponeurosis image still shows the right orientation, so all of them are used here.
    for path in tqdm(aponeurosis, desc="find mirrored copies"):
        for copy in comparison.find(_grey(path, True), set(fascicle))[:1]:
            comparison.mirror(copy)

    free, samples = set(fascicle), {}
    for path in tqdm([p for p in aponeurosis if p.name not in excluded["aponeurosis"]], desc="match both sets"):
        copies = comparison.find(_grey(path, False), free)
        free -= set(copies)
        samples["a" + path.stem[-4:]] = path, copies
    for path in tqdm(fascicle, desc="match fascicle images"):
        if path in free:  # none of these is mirrored, because mirrored files belong to an aponeurosis image
            copies = comparison.find(_grey(path, False), free)
            free -= set(copies)
            samples["f" + path.stem[-4:]] = path, copies

    def mask(kind, name):
        """-> mask file, whether it has to be flipped. The corrected masks already have the final orientation."""
        corrected = manual / kind / f"{Path(name).stem}.png"
        image = original / FOLDERS["fascicle_images"] / name
        return (corrected, False) if corrected.exists() else (original / FOLDERS[kind] / name, comparison.mirrored.get(image, False))

    rows = []
    for sample, (image, copies) in samples.items():
        in_aponeurosis_set = sample[0] == "a"
        masks = [mask("fascicle_masks", p.name) for p in copies]
        # Our annotation files are named after the ids of an earlier version of the data, in which some copies were still separate samples.
        # An annotation is used for the sample with its name, or, if there is no such sample, for the one that contains this copy.
        names = [sample] + sorted({"f" + p.stem[-4:] for p in copies} - {sample})
        rows.append({"id": sample, "image": image,
                     "aponeurosis_mask": mask("aponeurosis_masks", image.name)[0] if in_aponeurosis_set else None,
                     "fascicle_masks": [m for m, _ in masks], "mirrored_masks": [flip for _, flip in masks],
                     "annotations": [n for n in names if (n == sample or n not in samples) and (manual / "annotations" / f"{n}.json").exists()]})
    return pd.DataFrame(rows).set_index("id").sort_index()
