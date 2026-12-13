"""Local measurement: follow the protocol of a human rater as directly as possible.

* MT: vertical distance between the two edges at 10, 50 and 90 % of their common range, averaged.
* PA: angle between the fascicles in a thin band above the lower aponeurosis and the line fitted to this aponeurosis nearby,
  measured in many windows along the aponeurosis.
* FL: straight lines through many seed points. The direction of a line is the mean predicted orientation along it (found by
  iteration), its length is the distance between its intersections with the two aponeuroses.

The candidates for PA and FL are averaged with their confidence as weight, by a weighted median or midmean.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from geometry import SD_LIMITS_MM, ExtendedEdge, angle_between, confident_edges, edges_usable, line_hits_edge, mean_angle, weighted_median, weighted_midmean

MT_POSITIONS = (0.1, 0.5, 0.9)
PA_WINDOW_HALF_WIDTH_MM = 2.0
SEED_COLUMNS = 24
LINE_ITERATIONS = 4
LINE_SAMPLES = 200


@dataclass(frozen=True)
class LocalConfig:
    seed_depths: tuple = (0.3, 0.5, 0.7)  # depths of the FL seed points (0 = upper, 1 = lower aponeurosis)
    pa_band_mm: tuple = (0.5, 3.0)  # height range of the PA band above the lower edge
    pa_fit_mm: float = 5.0  # the lower aponeurosis is fitted over +- this length
    smooth: bool = False  # midmean and interpolated seed directions, instead of median and nearest pixel
    extend_edges_mm: float = None  # FL lines end at the visible edges (extended from a fit of this length), None: at straight fits


BASIC = LocalConfig()
TUNED = LocalConfig(seed_depths=(0.5, 0.7, 0.85), pa_band_mm=(0.3, 2.0), smooth=True)
VISIBLE_EDGES = LocalConfig(seed_depths=(0.5, 0.7, 0.85), pa_band_mm=(0.3, 2.0), smooth=True, pa_fit_mm=3.0, extend_edges_mm=60.0)


def local_measurement(angle, kappa, edges, valid, mm, config):
    """Measure one image -> dict(pa, fl, mt, lines); ``lines`` are the straight fits (slope, intercept) of the two edges."""
    out = dict(pa=np.nan, fl=np.nan, mt=np.nan, lines=None)
    if not edges_usable(edges):
        return out
    x = np.arange(valid.shape[1])
    seen = np.isfinite(edges)
    out["lines"] = lines = [np.polyfit(x[ok], edge[ok], 1) for edge, ok in zip(edges, seen)]
    both = np.nonzero(seen.all(0))[0]
    if len(both) > 20:
        x0, x1 = both.min(), both.max()
    else:
        x0, x1 = max(x[ok].min() for ok in seen), min(x[ok].max() for ok in seen)
    average = weighted_midmean if config.smooth else weighted_median
    out["mt"] = _thickness(edges, lines, x0, x1, mm)
    pa, weight = _pennation_candidates(angle, kappa, edges[1], valid, mm, config)
    if pa:
        out["pa"] = average(pa, weight)
    fl, weight = _fascicle_candidates(angle, kappa, edges, lines, x0, x1, valid, mm, config)
    if fl:
        out["fl"] = average(fl, weight)
    return out


def local_with_retries(prediction, valid, mm, config):
    """Local measurement, repeated with weaker limits for the edges until PA, FL and MT are found.

    The entry ``failed`` is True if the first attempt did not find all three."""
    for attempt in range(len(SD_LIMITS_MM)):
        edges = confident_edges(prediction, valid, mm, first_limit=attempt)
        out = local_measurement(prediction.angle, prediction.kappa * valid, edges, valid, mm, config)
        found = all(np.isfinite(out[variable]) for variable in ("pa", "fl", "mt"))
        if found:
            break
    out["failed"] = attempt > 0 or not found
    return out


def _thickness(edges, lines, x0, x1, mm):
    half = max(1, int(round(1.0 / mm)))
    values = []
    for position in MT_POSITIONS:
        centre = int(round(x0 + position * (x1 - x0)))
        part = edges[:, max(0, centre - half) : centre + half + 1]
        y = [np.nanmean(p) if np.isfinite(p).any() else np.polyval(line, centre) for p, line in zip(part, lines)]
        values.append((y[1] - y[0]) * mm)
    return float(np.mean(values))


def _pennation_candidates(angle, kappa, edge, valid, mm, config):
    x, y = np.arange(valid.shape[1]), np.arange(valid.shape[0])[:, None]
    seen = np.isfinite(edge)
    low, high = np.array(config.pa_band_mm) / mm
    half_window, half_fit = PA_WINDOW_HALF_WIDTH_MM / mm, config.pa_fit_mm / mm
    pa, weight = [], []
    for centre in np.arange(x[seen].min() + half_fit, x[seen].max() - half_fit + 1, max(2, half_window / 2)):
        near = seen & (np.abs(x - centre) <= half_fit)
        if near.sum() < 0.7 * (2 * half_fit):
            continue
        line = np.polyfit(x[near], edge[near], 1)
        height = np.polyval(line, x)[None, :]
        band = (np.abs(x - centre) <= half_window)[None, :] & (y < height - low) & (y > height - high) & valid
        if band.sum() < 10:
            continue
        direction, agreement = mean_angle(angle[band], kappa[band])
        pa.append(angle_between(direction, np.arctan(line[0])))
        weight.append(float(kappa[band].mean() * agreement))
    return pa, weight


def _fascicle_candidates(angle, kappa, edges, lines, x0, x1, valid, mm, config):
    h, w = valid.shape
    curves = None if config.extend_edges_mm is None else [ExtendedEdge(edge, config.extend_edges_mm / mm) for edge in edges]
    fl, weight = [], []
    for depth in config.seed_depths:
        for sx in np.linspace(x0 + 0.05 * (x1 - x0), x1 - 0.05 * (x1 - x0), SEED_COLUMNS):
            upper, lower = np.polyval(lines[0], sx), np.polyval(lines[1], sx)
            sy = upper + depth * (lower - upper)
            if not (0 <= sy <= h - 1 and valid[int(sy), int(sx)]):
                continue
            direction = _seed_direction(angle, kappa, sx, sy, config.smooth)
            for _ in range(LINE_ITERATIONS):
                d = np.array([np.cos(direction), np.sin(direction)])
                ends = _line_ends(sx, sy, d, lines, curves)
                if not np.isfinite(ends).all():
                    break
                t = np.linspace(min(ends), max(ends), LINE_SAMPLES)
                px, py = sx + t * d[0], sy + t * d[1]
                inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
                inside[inside] = valid[py[inside].astype(int), px[inside].astype(int)]
                if inside.sum() < 10:
                    break
                i, j = py[inside].astype(int), px[inside].astype(int)
                direction, agreement = mean_angle(angle[i, j], kappa[i, j])
            else:
                fl.append(abs(ends[1] - ends[0]) * mm)
                weight.append(float(kappa[i, j].mean() * agreement) * inside.mean() ** 2)  # long extrapolation counts less
    return fl, weight


def _seed_direction(angle, kappa, x, y, interpolate):
    if interpolate:
        z = complex(*(map_coordinates(kappa * f(2 * angle), [[y], [x]], order=1)[0] for f in (np.cos, np.sin)))
        if abs(z) > 0:
            return 0.5 * np.angle(z)
    return angle[int(y), int(x)]


def _line_ends(x, y, d, lines, curves):
    """Signed distances along the direction ``d`` from (x, y) to the upper and lower aponeurosis."""
    ends = []
    if curves is None:
        for slope, intercept in lines:
            denominator = d[1] - slope * d[0]
            ends.append(np.nan if abs(denominator) < 1e-6 else (slope * x + intercept - y) / denominator)
    else:
        for curve in curves:
            hits = np.array([sign * line_hits_edge((x, y), sign * d, curve, max_px=4000.0) for sign in (1.0, -1.0)])
            hits = hits[np.isfinite(hits)]
            ends.append(hits[np.argmin(np.abs(hits))] if len(hits) else np.nan)
    return ends
