"""Texture measurement: the fascicle orientation comes from the image itself, only the aponeuroses from the network.

Fascicles appear as bright lines in the muscle. A difference of two Gaussian filters keeps structures with the width of a
fascicle, and ``regions.projection_angle`` finds the direction of these lines in each region of the muscle. The orientation
field then goes through the same local measurement as the predicted one, so the errors of the orientation are independent
of the network. If PA, FL or MT is missing, the measurement is repeated with weaker limits for the edges. Unlike in the
other algorithms, a value found in this way is used, as in the submitted file.

``texture`` uses one filter scale and one division into regions, ``texture_multiscale`` the mean of 3 scales x 4 divisions, in
which regions without clear lines, or with lines parallel to the lower aponeurosis, are left out.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from extract_local import TUNED, local_with_retries
from geometry import Prediction, edges_usable, vectors_to_uv
from regions import KAPPA_SCALE, divide_muscle, fill, projection_estimates

SCALES_MM = ((0.10, 0.4), (0.15, 0.6), (0.2, 0.8))  # standard deviations of the two Gaussian filters
NORMALISATION_MM, NORMALISATION_CLIP = 2.0, 3.0
_THREE = ((0.12, 0.4), (0.4, 0.65), (0.65, 0.88))
_FOUR = tuple(zip(np.linspace(0.12, 0.88, 5)[:-1], np.linspace(0.12, 0.88, 5)[1:]))
DIVISIONS = ((3, _THREE), (5, _THREE), (3, ((0.12, 0.5), (0.5, 0.88))), (3, _FOUR))  # (windows, depth ranges)
MIN_CONTRAST = 0.66
MIN_EDGE_ANGLE_DEG = 4.0


def _smooth(a, weight, sigma):
    return gaussian_filter(a * weight, sigma) / np.maximum(gaussian_filter(weight, sigma), 1e-6)


def line_map(image, edges, valid, mm, scale):
    """Map in [0, 1] of bright lines in the muscle, normalised by their mean brightness in the neighbourhood."""
    upper, lower = np.where(np.isfinite(edges).all(0), edges, np.nan)
    y = np.arange(image.shape[0])[:, None]
    muscle = (y > upper[None]) & (y < lower[None]) & valid
    weight = valid.astype(np.float32)
    fine, coarse = (s / mm for s in scale)
    lines = np.maximum(_smooth(image, weight, fine) - _smooth(image, weight, coarse), 0) * muscle
    level = _smooth(lines, muscle.astype(np.float32), NORMALISATION_MM / mm)
    return (np.clip(lines / np.maximum(NORMALISATION_CLIP * level, 1e-6), 0, 1) * muscle).astype(np.float32)


def _measure(field, prediction, valid, mm):
    """Local measurement with the given orientation field and the edges of the network."""
    return local_with_retries(Prediction(vectors_to_uv(field), prediction.rows, prediction.row_mean, prediction.row_sd), valid, mm, TUNED)


def texture(image, prediction, edges, valid, mm):
    if not edges_usable(edges):
        return {}
    regions = divide_muscle(edges, valid, *DIVISIONS[0])
    if regions is None:
        return {}
    angle, contrast, _ = projection_estimates(line_map(image, edges, valid, mm, SCALES_MM[1]), regions)
    return _measure(fill(KAPPA_SCALE * contrast * np.exp(2j * angle), regions, valid), prediction, valid, mm)


def texture_multiscale(image, prediction, edges, valid, mm):
    if not edges_usable(edges):
        return {}
    divisions = [divide_muscle(edges, valid, *division) for division in DIVISIONS]
    if divisions[0] is None:
        return {}
    fields = []
    for scale in SCALES_MM:
        lines = line_map(image, edges, valid, mm, scale)
        for regions in divisions:
            angle, contrast, ok = projection_estimates(lines, regions)
            to_edge = np.abs((angle - regions.lower_edge_angle[:, None] + np.pi / 2) % np.pi - np.pi / 2)
            use = ok & (contrast >= MIN_CONTRAST) & ~(to_edge < np.radians(MIN_EDGE_ANGLE_DEG))
            fields.append(fill(KAPPA_SCALE * contrast * np.exp(2j * angle) * use, regions, valid, use))
    return _measure(np.mean(fields, 0), prediction, valid, mm)
