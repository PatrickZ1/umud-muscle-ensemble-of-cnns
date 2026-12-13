"""Aponeurosis edges as smooth paths through the whole image (dynamic programming).

``confident_edges`` treats each column separately. Here the two edges are the paths y(x) that collect the most evidence, with a
penalty on steep steps and on changes of the distance between the two edges. A weak or ambiguous column is thus decided
by its neighbours and by the other edge.
"""

from dataclasses import dataclass

import numpy as np

MAX_STEP_PX = 3  # per column
MIN_DISTANCE_MM = 2.0  # between the edges
COLUMN_STEP = 2  # every second column is used, with linear interpolation between them
REFINE_PX = 2  # the position is the mean row within +- this range, weighted with the evidence
EVIDENCE_FLOOR = 1e-3


@dataclass(frozen=True)
class PathConfig:
    slope_penalty: float = 0.3
    distance_penalty: float = 1.0


def _best_path(cost, slope_penalty, max_step, other=None, distance_penalty=0.0):
    """Row of every column that minimises the cost plus the penalties (Viterbi algorithm). ``other`` is the path of the other edge."""
    h, w = cost.shape
    steps = np.arange(-max_step, max_step + 1)
    total = cost[:, 0].astype(np.float64).copy()
    origin = np.zeros((w, h), np.int8)
    candidates = np.empty((len(steps), h))
    for x in range(1, w):
        change = 0.0 if other is None else float(other[x] - other[x - 1])
        penalty = slope_penalty * steps**2 + distance_penalty * (steps - change) ** 2
        candidates.fill(np.inf)
        for i, step in enumerate(steps):
            if step >= 0:
                candidates[i, step:] = total[: h - step] + penalty[i]
            else:
                candidates[i, : h + step] = total[-step:] + penalty[i]
        best = candidates.argmin(0)
        total = candidates[best, np.arange(h)] + cost[:, x]
        origin[x] = best
    y = np.zeros(w, int)
    y[-1] = int(np.argmin(total))
    for x in range(w - 1, 0, -1):
        y[x - 1] = y[x] - steps[origin[x, y[x]]]
    return y


def edge_paths(evidence, valid, mm, config):
    """Evidence (2, H, W) in [0, 1] for the upper and lower edge -> edges (2, W) and the evidence along them (2, W)."""
    h, w = valid.shape
    columns = np.flatnonzero(valid.any(0))
    edges, strength = np.full((2, w), np.nan), np.zeros((2, w))
    if len(columns) < 10:
        return edges, strength
    all_x = np.arange(columns.min(), columns.max() + 1)
    x = all_x[::COLUMN_STEP]
    cost = -np.log(np.asarray(evidence, np.float64)[:, :, x] + EVIDENCE_FLOOR)
    cost[:, ~valid[:, x]] = -np.log(EVIDENCE_FLOOR) + 5.0
    distance = max(1, int(round(MIN_DISTANCE_MM / mm)))
    slope_penalty, distance_penalty = config.slope_penalty * COLUMN_STEP, config.distance_penalty * COLUMN_STEP
    max_step = MAX_STEP_PX * COLUMN_STEP
    y = np.arange(h)[:, None]

    def second_path(k, other):
        """Path of edge ``k`` at the minimum distance from the other edge, None if the image has no room for it."""
        allowed = y >= other + distance if k == 1 else y <= other - distance
        if not allowed.any(0).all():
            return None
        return _best_path(np.where(allowed, cost[k], np.inf), slope_penalty, max_step, other, distance_penalty)

    upper = _best_path(cost[0], slope_penalty, max_step)
    for k in (1, 0, 1):  # each edge is searched again with the other one known
        path = second_path(k, lower if k == 0 else upper)
        if path is None:
            return edges, strength
        upper, lower = (path, lower) if k == 0 else (upper, path)

    for k, path in enumerate((upper, lower)):
        e = evidence[k][:, x]
        rows = np.clip(path[None] + np.arange(-REFINE_PX, REFINE_PX + 1)[:, None], 0, h - 1)
        weight = np.take_along_axis(e, rows, 0) + 1e-9
        edges[k, all_x] = np.interp(all_x, x, (rows * weight).sum(0) / weight.sum(0))
        strength[k, all_x] = np.interp(all_x, x, e[path, np.arange(len(x))])
    return edges, strength
