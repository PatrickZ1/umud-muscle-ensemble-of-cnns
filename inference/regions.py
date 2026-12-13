"""Piecewise constant orientation fields: one fascicle angle per region of the muscle.

The muscle is divided into overlapping windows along x and depth ranges between the two aponeuroses (0 = upper edge, 1 = lower
edge). Each region gives one orientation, written as complex number confidence * exp(2i angle), and ``fill`` turns these
numbers into a field by linear interpolation between the windows.
"""

from dataclasses import dataclass

import numpy as np

KAPPA_SCALE = 50.0  # confidence of a region with a perfect estimate, on the scale of the networks
MIN_REGION_PX = 400
ANGLES = np.radians(np.arange(-70.0, 70.0 + 1e-9, 0.5))  # candidate angles of ``projection_angle``


@dataclass
class Regions:
    depth: np.ndarray  # (H, W) relative depth of every pixel
    depth_ranges: tuple
    centres: np.ndarray  # window centres (px)
    pixels: list  # pixels[window][depth range] = (rows, columns)
    lower_edge_angle: np.ndarray  # per window, rad


def divide_muscle(edges, valid, n_windows, depth_ranges):
    """Windows overlap by half their width. Returns None if fewer than 20 columns show both edges."""
    h, w = valid.shape
    ok = np.isfinite(edges).all(0) & valid.any(0)
    if ok.sum() < 20:
        return None
    x0, x1 = np.flatnonzero(ok)[[0, -1]] + (0, 1)
    upper, lower = np.where(ok, edges, np.nan)
    depth = (np.arange(h)[:, None] - upper[None]) / np.maximum(lower - upper, 1)[None]
    width = (x1 - x0) / (n_windows - (n_windows - 1) * 0.5)
    centres, pixels, angles = [], [], []
    for i in range(n_windows):
        a = int(x0 + i * width * 0.5)
        b = int(min(x1, a + width))
        centres.append(0.5 * (a + b))
        columns = np.arange(a, b)[ok[a:b]]
        angles.append(np.arctan(np.polyfit(columns, edges[1, columns], 1)[0]) if len(columns) > 10 else np.nan)
        cells = []
        for d0, d1 in depth_ranges:
            rows, cols = np.nonzero(valid[:, a:b] & (depth[:, a:b] >= d0) & (depth[:, a:b] < d1))
            cells.append((rows, cols + a))
        pixels.append(cells)
    return Regions(depth, tuple(depth_ranges), np.array(centres), pixels, np.array(angles))


def projection_angle(q, rows, cols):
    """Direction of the lines in a map, from the values ``q`` of its pixels -> (angle in rad, contrast in [0, 1]).

    For each candidate angle the pixels are projected along this direction, i.e. averaged over parallel lines. If the angle is that of
    the fascicles, bright and dark lines stay separate and the variance between the averages is largest.
    """
    x, y = cols.astype(float), rows.astype(float)
    score = np.empty(len(ANGLES))
    for i, angle in enumerate(ANGLES):
        line = -x * np.sin(angle) + y * np.cos(angle)
        line = np.round(line - line.min()).astype(int)
        total, count = np.bincount(line, q), np.bincount(line).astype(float)
        used = count > 0.5
        mean = total[used] / count[used]
        overall = total[used].sum() / count[used].sum()
        score[i] = (count[used] * (mean - overall) ** 2).sum() / count[used].sum()
    best = int(np.argmax(score))
    angle = ANGLES[best]
    if 0 < best < len(ANGLES) - 1:  # vertex of the parabola through the best score and its two neighbours
        left, middle, right = score[best - 1 : best + 2]
        curvature = left - 2 * middle + right
        if curvature < 0:
            angle = angle + 0.5 * (left - right) / curvature * (ANGLES[1] - ANGLES[0])
    return angle, max((score[best] - np.median(score)) / max(score[best], 1e-12), 0.0)


def projection_estimates(q, regions):
    """``projection_angle`` in every region with enough pixels -> angle, contrast, mask of estimated regions (windows, depths)."""
    shape = len(regions.centres), len(regions.depth_ranges)
    angle, contrast, ok = np.zeros(shape), np.zeros(shape), np.zeros(shape, bool)
    for i, cells in enumerate(regions.pixels):
        for j, (rows, cols) in enumerate(cells):
            if len(rows) >= MIN_REGION_PX:
                angle[i, j], contrast[i, j] = projection_angle(q[rows, cols], rows, cols)
                ok[i, j] = True
    return angle, contrast, ok


def fill(values, regions, valid, use=None):
    """Field (H, W) of complex orientations from the values (windows, depths) of the regions.

    Along x the values are interpolated between the window centres, over the windows marked in ``use`` (default: all; a region
    without estimate then has the value 0 and lowers the confidence of its neighbours). Along y every pixel takes the value
    of the nearest depth range that has one.
    """
    x = np.arange(valid.shape[1])
    per_depth = []
    for j in range(len(regions.depth_ranges)):
        w = np.ones(len(regions.centres), bool) if use is None else use[:, j]
        if w.any():
            per_depth.append(np.interp(x, regions.centres[w], values[w, j].real) + 1j * np.interp(x, regions.centres[w], values[w, j].imag))
        else:
            per_depth.append(np.zeros(len(x), complex))
    out = np.zeros(valid.shape, complex)
    present = [j for j, v in enumerate(per_depth) if np.abs(v).max() > 0]
    if not present:
        return out
    centre = np.array([0.5 * sum(regions.depth_ranges[j]) for j in present])
    nearest = np.argmin(np.abs(regions.depth[None] - centre[:, None, None]), axis=0)
    for i, j in enumerate(present):
        out = np.where((nearest == i) & valid, per_depth[j][None], out)
    return out * ((regions.depth > 0) & (regions.depth < 1))
