"""Image table and image loading.

The table has one row per image. The measurements depend on all of its values:

* ``px_per_cm``: vertical scale, the number of pixel rows per centimetre
* ``pixel_aspect``: horizontal pixels per centimetre divided by vertical pixels per centimetre, 1 for square pixels
* ``roi_left``, ``roi_top``, ``roi_right``, ``roi_bottom``: rectangle with the ultrasound image, without rulers and text (px)
* ``group``: device group A to E, or ``unknown``

``input_images`` finds these values for a normal run. Only the fit of the ensemble (``run_inference.py --fit-ensemble``) uses the verified
table of the challenge images, ``reference_annotations/challenge_images.csv``, which identifies an image by the SHA-256 checksum of its file.
"""

import hashlib
import json
import zlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from settings import CACHE_VERSION, IMAGE_SIZE, REFERENCES

ROI = ["roi_left", "roi_top", "roi_right", "roi_bottom"]
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def file_checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) if Path(folder).is_dir() else []


@dataclass(frozen=True)
class ImageData:
    """One image with its table row."""

    path: Path
    name: str  # for the output and the seed; for the fit, a renamed challenge image gets its original name back
    checksum: str  # content of the file, so that the cache never returns the measurements of another image
    px_per_cm: float
    pixel_aspect: float
    roi: tuple
    group: str

    @property
    def seed(self):
        """Seed of the random variants of the test-time augmentation. The submitted file was computed with seeds from the original file
        names, so a renamed copy of an image gets other noise and slightly different measurements."""
        return zlib.crc32(self.name.encode())

    @property
    def key(self):
        """Identifies everything that a measurement depends on, except the network."""
        content = [CACHE_VERSION, self.checksum, self.seed, round(self.px_per_cm, 6), self.pixel_aspect, self.roi, self.group]
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()[:24]

    @property
    def inner_roi(self):
        """The region without its outermost pixels, which often show the frame of the image."""
        left, top, right, bottom = self.roi
        return left + 1, top + 1, right - 1, bottom - 1

    @property
    def mm_per_px(self):
        """Vertical size of one pixel of ``pixels``."""
        left, top, right, bottom = self.inner_roi
        return 10.0 / (self.px_per_cm * IMAGE_SIZE / max(right - left, bottom - top))

    @cached_property
    def pixels(self):
        """Region of interest, scaled to 512 x 512 px with black padding, grey values 0 to 255."""
        with Image.open(self.path) as image:
            region = image.crop(self.inner_roi).convert("L")
        return np.asarray(ImageOps.pad(region, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS, color=0))

    @cached_property
    def valid(self):
        """Mask of the pixels that are not padding."""
        left, top, right, bottom = self.inner_roi
        region = Image.new("L", (right - left, bottom - top), 255)
        return np.asarray(ImageOps.pad(region, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST, color=0)) > 0

    @property
    def network_input(self):
        return (self.pixels.astype(np.float32) - 127.5) / 127.5


def read_challenge_table():
    return pd.read_csv(REFERENCES / "challenge_images.csv", float_precision="round_trip")


def image_data(path, name, checksum, row):
    return ImageData(Path(path), name, checksum, float(row.px_per_cm), float(row.pixel_aspect), tuple(int(getattr(row, c)) for c in ROI), str(row.group))


def load_challenge_images(folder):
    """(images in the order of the verified table, list of problems). Without problems, the list has one entry per table row."""
    table = read_challenge_table()
    known = set(table.sha256)
    found, unknown, copies = {}, [], []
    for path in list_images(folder):
        checksum = file_checksum(path)
        if checksum in found:
            copies.append(path.name)
        elif checksum in known:
            found[checksum] = path
        else:
            unknown.append(path.name)
    missing = table.image_name[~table.sha256.isin(found)].tolist()
    problems = []
    if unknown:
        problems.append(f"not original challenge images ({len(unknown)}): {_shorten(unknown)}")
    if copies:
        problems.append(f"copies of other challenge images ({len(copies)}): {_shorten(copies)}")
    if missing:
        problems.append(f"missing challenge images ({len(missing)} of {len(table)}): {_shorten(missing)}")
    images = [image_data(found[row.sha256], row.image_name, row.sha256, row) for row in table.itertuples() if row.sha256 in found]
    return images, problems


def _shorten(names, n=5):
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")
