"""Measurements from a segmentation (upper aponeurosis, lower aponeurosis, fascicles).

The masks are converted to the form of a direct prediction (``geometry.Prediction``), so that the same measurements can be used.

* Edges: the inner edge of an aponeurosis lies where its probability drops towards the muscle.
* Orientation, first way (``segments``): connected parts of the fascicle mask are replaced by straight segments. They give
  the orientation where they lie, and a weak structure tensor of the mask gives it elsewhere. The segments are measured like
  traced fascicles, and their orientation field also with the local measurement.
* Orientation, second way (``projection``): the direction with the sharpest line profile in each region of the muscle, as for
  the image texture, with edges from smooth paths through the image.
"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import correlate1d, find_objects, gaussian_filter, label

from edge_paths import PathConfig, edge_paths
from extract_local import BASIC, LocalConfig, local_with_retries
from extract_traced import MAX_INSERTION_GAP_MM, TracedConfig, complete_with_local, traced_measurement
from geometry import ExtendedEdge, Prediction, confident_edges, edges_usable, mask_prediction, vectors_to_uv
from regions import KAPPA_SCALE, divide_muscle, fill, projection_estimates

EDGE_POWER, EDGE_FLOOR = 16.0, 0.1  # edge distribution = (decrease of the probability + floor) ** power
GRADIENT_SIGMA_PX, TENSOR_SIGMA_PX = 1.0, 10.0
BACKGROUND_WEIGHT = 0.1  # of the structure tensor, relative to its confidence
SEGMENT_KAPPA = 300.0
MIN_PROBABILITY = 1e-4  # of the network outputs (``predict.py``); used outside the image too, so that no edge appears at its border
SEGMENT_THRESHOLD = 0.4
MIN_SEGMENT_MM = 4.0
MAX_WIDTH_RATIO = 0.35  # of the standard deviations across and along a segment
MAX_EXTENSION_MM = 8.0  # segments ending this close to the lower edge are extended to it

SEGMENT_LINES = TracedConfig(line_part=1.0, pa_band_mm=(1.0, 5.0), group_mm=1.0)
SEGMENT_LOCAL = LocalConfig(seed_depths=(0.4, 0.65, 0.85), smooth=True, pa_fit_mm=3.0)
PATHS = PathConfig()
PATH_SD_PX, WEAK_PATH_SD_PX = 1.0, 6.0  # assumed standard deviation of a path on full evidence, and its increase without evidence
WINDOWS, DEPTH_RANGES = 3, ((0.08, 0.4), (0.4, 0.7), (0.7, 0.92))


def _decrease_towards_muscle(upper, lower):
    """Decrease of the upper mask from each row to the next, and of the lower mask from each row to the previous one."""
    zero = np.zeros((1, upper.shape[1]))
    return np.clip(np.stack([upper - np.vstack([upper[1:], zero]), lower - np.vstack([zero, lower[:-1]])]), 0, None)


# ---------------------------------------------------------------------------------------------- fascicle segments
def _gaussian(sigma, derivative=False):
    r = int(round(3 * sigma))
    t = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    g /= g.sum()
    return -t / sigma**2 * g if derivative else g


def _structure_tensor(p):
    """Orientation of the lines in a mask as complex field; the confidence is the squared coherence of the gradients."""
    smooth, slope, wide = _gaussian(GRADIENT_SIGMA_PX), _gaussian(GRADIENT_SIGMA_PX, derivative=True), _gaussian(TENSOR_SIGMA_PX)

    def filtered(a, along_y, along_x):
        return correlate1d(correlate1d(a, along_x, axis=1, mode="nearest"), along_y, axis=0, mode="nearest")

    gx, gy = filtered(p, smooth, slope), filtered(p, slope, smooth)
    xx, xy, yy = (filtered(a, wide, wide) for a in (gx * gx, gx * gy, gy * gy))
    z = (xx - yy) + 2j * xy  # doubled angle of the gradient; the lines are perpendicular to it
    coherence = np.abs(z) / (xx + yy + 1e-8)
    return -np.exp(1j * np.angle(z)) * KAPPA_SCALE * coherence**2


def _find_segments(p, valid, upper, lower, mm):
    """Straight segments of the fascicle mask -> list of (points from the upper to the lower end, reaches the lower edge)."""
    x, y = np.arange(valid.shape[1]), np.arange(valid.shape[0])[:, None]
    muscle = valid & (y > upper(x)[None]) & (y < lower(x)[None])
    parts, _ = label((p > SEGMENT_THRESHOLD) & muscle, structure=np.ones((3, 3)))
    segments = []
    for k, box in enumerate(find_objects(parts)):
        rows, cols = np.nonzero(parts[box] == k + 1)
        if len(rows) < 3:
            continue
        points = np.stack([cols + box[1].start, rows + box[0].start], -1).astype(float)
        centre = points.mean(0)
        variance, axes = np.linalg.eigh(np.cov((points - centre).T))
        if variance[1] <= 0 or np.sqrt(max(variance[0], 0) / variance[1]) > MAX_WIDTH_RATIO:
            continue
        d = axes[:, 1] if axes[1, 1] >= 0 else -axes[:, 1]  # downwards
        t = (points - centre) @ d
        if np.ptp(t) * mm < MIN_SEGMENT_MM:
            continue
        line = centre + np.arange(t.min(), t.max() + 1e-9, 1.0)[:, None] * d
        gap = (lower(line[-1, 0]) - line[-1, 1]) * mm
        if 0 < gap <= MAX_EXTENSION_MM:
            extension = line[-1] + np.arange(1.0, 4 * gap / mm + 2)[:, None] * d
            extension = extension[np.cumsum(extension[:, 1] >= lower(extension[:, 0])) == 0]
            line = np.concatenate([line, extension])
            gap = (lower(line[-1, 0]) - line[-1, 1]) * mm
        segments.append((line, bool(gap <= MAX_INSERTION_GAP_MM)))
    return segments


def _draw_segments(segments, background):
    """Orientation field with the directions of the segments (drawn 3 px wide) on a weak background."""
    h, w = background.shape
    field = BACKGROUND_WEIGHT * background
    for line, _ in segments:
        d = line[-1] - line[0]
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            cols = np.clip(np.round(line[:, 0]).astype(int) + dx, 0, w - 1)
            rows = np.clip(np.round(line[:, 1]).astype(int) + dy, 0, h - 1)
            field[rows, cols] = SEGMENT_KAPPA * np.exp(2j * np.arctan2(d[1], d[0]))
    return field


def segment_measurements(p, valid, mm):
    """Probabilities (3, H, W) -> two measurements, ``None`` without usable edges: the segments as fascicles, completed by the
    basic local measurement where they fail, and the orientation field of the segments measured locally."""
    fascicles = np.where(valid, p[2], MIN_PROBABILITY)
    p = np.where(valid[None], p, 0.0)
    upper, lower = p[0] * (1 - p[1]), p[1] * (1 - p[0])  # outside the muscle both masks can respond to the same band
    rows = (_decrease_towards_muscle(upper, lower) + EDGE_FLOOR) ** EDGE_POWER
    rows = (rows / rows.sum(1, keepdims=True)).astype(np.float32)
    prediction = mask_prediction(Prediction(vectors_to_uv(_structure_tensor(fascicles)), rows), valid)
    edges = confident_edges(prediction, valid, mm)
    if not edges_usable(edges):
        return None, None
    segments = _find_segments(fascicles, valid, *(ExtendedEdge(edge, SEGMENT_LINES.edge_fit_mm / mm) for edge in edges), mm)
    prediction = replace(prediction, uv=vectors_to_uv(_draw_segments(segments, prediction.vectors)))
    traced = traced_measurement(prediction, edges, valid, mm, SEGMENT_LINES, paths=segments)
    traced = complete_with_local(traced, local_with_retries(prediction, valid, mm, BASIC))
    return traced, local_with_retries(prediction, valid, mm, SEGMENT_LOCAL)


# ---------------------------------------------------------------------------------------------- line profiles
def projection_measurement(p, valid, mm):
    """Probabilities (3, H, W) -> measurement with edges from smooth paths and the orientation from line profiles, or None."""
    masked = np.where(valid[None], p, 0.0).astype(np.float64)
    evidence = np.stack([gaussian_filter(e, (1.0, 2.0)) for e in _decrease_towards_muscle(masked[0], masked[1])])
    evidence = np.clip(evidence / np.maximum(evidence.max(axis=1, keepdims=True), 0.2), 0, 1)
    paths, strength = edge_paths(evidence, valid, mm, PATHS)
    regions = divide_muscle(paths, valid, WINDOWS, DEPTH_RANGES)
    if regions is None:
        return None
    angle, contrast, _ = projection_estimates(np.clip(p[2], 0, 1), regions)
    field = fill(KAPPA_SCALE * contrast * np.exp(2j * angle), regions, valid)
    prediction = mask_prediction(Prediction(vectors_to_uv(field), _path_distribution(paths, strength, valid.shape[0])), valid)
    return local_with_retries(prediction, valid, mm, BASIC)


def _path_distribution(paths, strength, height):
    """Gaussian row distribution around each path, wider where the evidence is weak, so that ``confident_edges`` can reject it."""
    y = np.arange(height, dtype=np.float64)[:, None]
    sd = PATH_SD_PX + WEAK_PATH_SD_PX * (1 - np.clip(strength, 0, 1))
    rows = np.exp(-0.5 * ((y[None] - paths[:, None]) / sd[:, None]) ** 2)
    rows = np.where(np.isfinite(paths)[:, None], rows / np.maximum(rows.sum(1, keepdims=True), 1e-12), 1.0 / height)
    return rows.astype(np.float32)
