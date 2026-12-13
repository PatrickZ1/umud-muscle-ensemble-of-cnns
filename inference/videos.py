"""Groups of images that are frames of one video.

Two images belong together if they have the same size, region of interest and scale, and if small versions of their regions of interest
correlate by more than 0.85, directly or through other images. All pairs are compared, so neither the order nor the names of the images matter.
"""

import numpy as np
from PIL import Image
from scipy.sparse.csgraph import connected_components

MIN_CORRELATION, THUMBNAIL, SCALE_TOLERANCE = 0.85, (48, 32), 0.5  # SCALE_TOLERANCE in px per cm


def _thumbnail(image):
    with Image.open(image.path) as file:
        small = file.convert("L").crop(image.roi).resize(THUMBNAIL, Image.Resampling.BILINEAR)
        size = file.size
    x = np.asarray(small, float).ravel()
    return (x - x.mean()) / (x.std() + 1e-6), (*size, *image.roi)


def find_videos(images):
    """Video number of each image, -1 for an image that belongs to no video."""
    x, layouts = zip(*map(_thumbnail, images))
    x, scale = np.array(x), np.array([image.px_per_cm for image in images])
    same_layout = np.array([[a == b for b in layouts] for a in layouts])
    linked = (x @ x.T / x.shape[1] > MIN_CORRELATION) & same_layout & (np.abs(scale[:, None] - scale) < SCALE_TOLERANCE)
    _, video = connected_components(linked, directed=False)
    return np.where(np.bincount(video)[video] > 1, video, -1)
