"""Traced fascicles: follow the predicted orientation field like streamlines and measure each traced fascicle.

From a grid of seed points a path is followed in both directions until it leaves the image, reaches an aponeurosis or the
confidence drops. The visible path is replaced by one straight line, drawn through its lower end in the mean direction of (the
lower part of) the path and extended to both aponeuroses. FL is the length of this line. PA is the angle between the path
just above the lower aponeurosis and this aponeurosis. Neighbouring lines are grouped into fascicles, and PA and FL are weighted
medians over the fascicles.

``long_lines`` is a variant for FL that stays closer to the protocol of a human rater: it only uses three long and
confident traces that end at different positions.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates

from geometry import ExtendedEdge, angle_between, edges_usable, line_hits_edge, mean_angle, weighted_median

SEED_DISTANCE_MM = 2.0
SEED_DEPTHS = (0.3, 0.5, 0.7)
FIELD_SMOOTHING_PX = 2.0
MIN_RELATIVE_CONFIDENCE = 0.15  # tracing stops below this fraction of the median confidence in the muscle
MIN_PATH_MM = 5.0
MIN_FIT_MM = 4.0  # shortest part of a path used for the direction of its line
MIN_HEIGHT_MM = 0.5  # points closer to the lower edge are not used: there the field follows the aponeurosis
MAX_INSERTION_GAP_MM = 1.5  # PA only from paths that end this close to the lower edge
EDGE_FIT_MM = 5.0
MIN_ANGLE_DEG = 3.0  # lines almost parallel to an aponeurosis are dropped
MAX_LENGTH_MM = 300.0
MIN_FASCICLES = 3

LONG_LINES = 3
LONG_LINE_DISTANCE_MM = 3.0
LONG_LINE_PART = 0.5


@dataclass(frozen=True)
class TracedConfig:
    line_part: float = 0.5  # the direction of a line is averaged over this (lower) part of the visible path
    edge_fit_mm: float = 15.0  # the edges are extended by straight lines fitted to this length
    pa_band_mm: tuple = (0.5, 3.0)  # height range above the lower edge used for PA
    group_mm: float = 2.0  # lines whose lower ends fall into the same interval of this width form one fascicle


HALF_PATH = TracedConfig()
WHOLE_PATH = TracedConfig(line_part=1.0, edge_fit_mm=30.0)
WHOLE_PATH_LONG_FIT = TracedConfig(line_part=1.0, edge_fit_mm=60.0)


@dataclass
class Fascicle:
    path: np.ndarray  # (n, 2) points (x, y) from the upper to the lower end
    lower_x: float  # x of the intersection of the line with the lower edge
    length: float  # mm
    pa: float  # deg, NaN if the path ends too far from the lower edge
    weight: float


# ---------------------------------------------------------------------------------------------- tracing
def trace(field, valid, upper, lower, seeds, min_confidence):
    """Streamlines of a complex orientation field from the seeds (n, 2) -> list of (path, reached the lower edge)."""
    h, w = valid.shape
    n = len(seeds)

    def direction(points):
        real, imag = (map_coordinates(part, points.T[::-1], order=1, mode="nearest") for part in (field.real, field.imag))
        a = 0.5 * np.arctan2(imag, real)
        return np.stack([np.cos(a), np.sin(a)], -1), np.hypot(real, imag)

    def aligned(d, reference):
        return np.where((d * reference).sum(1, keepdims=True) < 0, -d, d)

    halves, reached = [], np.zeros(n, bool)
    for downwards in (False, True):
        p = seeds.astype(float).copy()
        d, _ = direction(p)
        d = np.where((d[:, 1:] < 0) if downwards else (d[:, 1:] > 0), -d, d)
        active = np.ones(n, bool)
        points = [p.copy()]
        for _ in range(int(2.5 * max(h, w))):  # steps of 1 px with the midpoint rule
            if not active.any():
                break
            d_start = aligned(direction(p)[0], d)
            d_middle, confidence = direction(p + 0.5 * d_start)
            d_middle = aligned(d_middle, d_start)
            q = p + d_middle
            column, row = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
            inside = (column >= 0) & (column < w) & (row >= 0) & (row < h)
            inside[inside] = valid[row[inside], column[inside]]
            below = q[:, 1] >= lower(q[:, 0])
            stop = active & (~inside | (confidence < min_confidence) | (q[:, 1] <= upper(q[:, 0])) | below)
            if downwards:
                reached |= stop & below & inside
            active &= ~stop
            p = np.where(active[:, None], q, p)
            d = np.where(active[:, None], d_middle, d)
            points.append(np.where(active[:, None], q, np.nan))
        halves.append(np.stack(points))
    paths = []
    for i in range(n):
        up, down = (half[:, i][np.isfinite(half[:, i, 0])] for half in halves)
        paths.append((np.concatenate([up[::-1], down[1:]]), bool(reached[i])))
    return paths


def _trace_muscle(field, edges, valid, upper, lower, mm):
    h, w = valid.shape
    both = np.nonzero(np.isfinite(edges).all(0))[0]
    x0, x1 = (both.min(), both.max()) if len(both) > 20 else (max(upper.first, lower.first), min(upper.last, lower.last))
    columns = np.arange(x0 + 2, x1 - 1, SEED_DISTANCE_MM / mm)
    seeds = np.array([(x, upper(x) + depth * (lower(x) - upper(x))) for depth in SEED_DEPTHS for x in columns])
    if len(seeds) == 0:
        return []
    column, row = (np.clip(np.round(seeds[:, i]).astype(int), 0, size - 1) for i, size in ((0, w), (1, h)))
    seeds = seeds[valid[row, column]]
    y = np.arange(h)[:, None]
    muscle = valid & (y > upper(np.arange(w))[None]) & (y < lower(np.arange(w))[None])
    confidence = MIN_RELATIVE_CONFIDENCE * np.median(np.abs(field)[muscle]) if muscle.any() else 0.0
    return trace(field, valid, upper, lower, seeds, confidence)


# ---------------------------------------------------------------------------------------------- measurement
def traced_measurement(prediction, edges, valid, mm, config, paths=None):
    """Measure one image -> dict(pa, fl, fascicles, upper, lower).

    ``paths`` can supply other paths than traced ones (the segments of a segmentation), as list of (path, reached the lower edge).
    """
    out = dict(pa=np.nan, fl=np.nan, fascicles=[], upper=None, lower=None)
    if not edges_usable(edges):
        return out
    upper, lower = (ExtendedEdge(edge, config.edge_fit_mm / mm) for edge in edges)
    out.update(upper=upper, lower=lower)
    z = prediction.vectors * valid
    field = gaussian_filter(z.real, FIELD_SMOOTHING_PX) + 1j * gaussian_filter(z.imag, FIELD_SMOOTHING_PX)
    if paths is None:
        paths = _trace_muscle(field, edges, valid, upper, lower, mm)
    fascicles = [_measure_path(path, reached, field, edges[1], upper, lower, mm, config) for path, reached in paths]
    out["fascicles"] = fascicles = [f for f in fascicles if f is not None]
    if not fascicles:
        return out
    table = pd.DataFrame([dict(fl=f.length, pa=f.pa, w=f.weight, group=int(np.round(f.lower_x / (config.group_mm / mm)))) for f in fascicles])
    groups = table.groupby("group").agg(fl=("fl", "median"), pa=("pa", "median"), w=("w", "mean"))
    for name in ("fl", "pa"):
        g = groups[(groups.w > 0) & groups[name].notna()]
        if len(g) >= MIN_FASCICLES:
            out[name] = weighted_median(g[name], g.w)
    return out


def complete_with_local(traced, local):
    """MT and all missing values from the local measurement. The entries ``pa_failed`` and ``fl_failed`` mark the replaced values."""
    out = dict(traced, mt=local["mt"])
    for variable in ("pa", "fl"):
        out[f"{variable}_failed"] = not np.isfinite(traced[variable])
        if out[f"{variable}_failed"]:
            out[variable] = local[variable]
    return out


def _measure_path(path, reached, field, edge, upper, lower, mm, config):
    """``Fascicle`` of one path, or None if it cannot be measured."""
    if len(path) < 3:
        return None
    arc = _arc_length(path)
    visible = arc[-1] * mm
    if visible < MIN_PATH_MM:
        return None
    h, w = field.shape
    z = field[np.clip(np.round(path[:, 1]).astype(int), 0, h - 1), np.clip(np.round(path[:, 0]).astype(int), 0, w - 1)]
    angle, confidence = 0.5 * np.angle(z), np.abs(z)
    height = (lower(path[:, 0]) - path[:, 1]) * mm
    part = (arc >= arc[-1] - max(config.line_part * arc[-1], MIN_FIT_MM / mm)) & (height >= MIN_HEIGHT_MM)
    if part.sum() < 3:
        return None
    direction, agreement = mean_angle(angle[part], confidence[part])
    line = _line_between_edges(path[-1], direction, upper, lower)
    if line is None:
        return None
    length = np.linalg.norm(line[0] - line[1]) * mm
    if length > MAX_LENGTH_MM or _smallest_edge_angle(direction, line, upper, lower) < MIN_ANGLE_DEG:
        return None
    pa = np.nan
    if reached or height[-1] <= MAX_INSERTION_GAP_MM:
        low, high = config.pa_band_mm
        part = (height >= low) & (height <= high)
        if part.sum() < 2:
            part = arc >= arc[-1] - EDGE_FIT_MM / mm
        near = np.nonzero(np.isfinite(edge) & (np.abs(np.arange(w) - path[-1, 0]) <= EDGE_FIT_MM / mm))[0]
        slope = np.polyfit(near, edge[near], 1)[0] if len(near) >= 5 else lower.slope(path[-1, 0])
        pa = angle_between(mean_angle(angle[part], confidence[part])[0], np.arctan(slope))
    return Fascicle(path, line[1][0], length, pa, float(confidence.mean() * agreement * min(1.0, visible / length)))


def _arc_length(path):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])


def _line_between_edges(point, direction, upper, lower):
    """End points of the line through ``point``, or None if it misses an edge."""
    d = np.array([np.cos(direction), np.sin(direction)])
    d = -d if d[1] > 0 else d  # upwards
    up, down = line_hits_edge(point, d, upper), line_hits_edge(point, -d, lower)
    if not (np.isfinite(up) and np.isfinite(down)):
        return None
    return point + up * d, point - down * d


def _smallest_edge_angle(direction, line, upper, lower):
    return min(angle_between(direction, np.arctan(edge.slope(end[0]))) for edge, end in zip((upper, lower), line))


# ---------------------------------------------------------------------------------------------- three longest lines
def long_lines(traced, prediction, valid, mm):
    """Mean length of at most three long fascicles of ``traced_measurement``, with lines fitted to the lower half of the paths."""
    if not traced["fascicles"]:
        return np.nan
    upper, lower = traced["upper"], traced["lower"]
    z = prediction.vectors * valid
    confidence = np.hypot(gaussian_filter(z.real, FIELD_SMOOTHING_PX), gaussian_filter(z.imag, FIELD_SMOOTHING_PX))
    confidence = np.clip(confidence / max(np.percentile(confidence[valid], 90), 1e-9), 0, 1)
    h, w = valid.shape
    lines = []
    for path in (f.path for f in traced["fascicles"]):
        arc = _arc_length(path)
        usable = (lower(path[:, 0]) - path[:, 1]) * mm >= MIN_HEIGHT_MM
        part = usable & (arc >= arc[-1] * (1.0 - LONG_LINE_PART))
        if part.sum() < 3 or (arc[part][-1] - arc[part][0]) * mm < MIN_FIT_MM:
            part = usable
        if part.sum() < 3:
            continue
        points = path[part] * mm
        centre = points.mean(0)
        d = np.linalg.svd(points - centre, full_matrices=False)[2][0]  # total least squares
        direction = np.arctan2(d[1], d[0])
        line = _line_between_edges(centre / mm, direction, upper, lower)
        if line is None:
            continue
        length = np.linalg.norm(line[0] - line[1]) * mm
        if length > MAX_LENGTH_MM or _smallest_edge_angle(direction, line, upper, lower) < MIN_ANGLE_DEG:
            continue
        rows, cols = np.clip(np.round(path[:, 1]).astype(int), 0, h - 1), np.clip(np.round(path[:, 0]).astype(int), 0, w - 1)
        lines.append((arc[-1] * mm * max(float(confidence[rows, cols].mean()), 1e-6), line[1][0], length))
    chosen = []
    for score, x, length in sorted(lines, key=lambda line: -line[0]):
        if all(abs(x - other) * mm >= LONG_LINE_DISTANCE_MM for other, _ in chosen):
            chosen.append((x, length))
        if len(chosen) == LONG_LINES:
            break
    return float(np.mean([length for _, length in chosen])) if chosen else np.nan
