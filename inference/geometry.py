"""Common parts of the measurement algorithms: the prediction of a network, aponeurosis edges, and angles.

All algorithms work on the region of interest, scaled and padded to 512 x 512 px and then resampled along x, so that a pixel has
the same physical size in both directions (``to_isotropic``). Coordinates are in pixels with y pointing down; ``mm`` is the
pixel size in millimetres. The "upper" and "lower" edge are the edges of the superficial and deep aponeurosis that face the
muscle. Missing values are NaN.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_erosion

SD_LIMITS_MM = (0.5, 1.0, 2.0, 5.0)  # an edge position is used if its standard deviation is below the first sufficient limit
MIN_EDGE_COLUMNS = 40  # a limit is sufficient if it leaves this many columns
PADDING_MARGIN_PX = 4


@dataclass
class Prediction:
    """Pooled output of a direct network, or a segmentation converted to the same form.

    uv: (2, H, W) fascicle orientation as sqrt(kappa) * (cos 2a, sin 2a), with angle a (rad) and confidence kappa
    rows: (2, H, W) probability of each row to contain the upper / lower edge, for every column
    row_mean, row_sd: (2, W) mean and standard deviation of these distributions (px)
    """

    uv: np.ndarray
    rows: np.ndarray
    row_mean: np.ndarray = None
    row_sd: np.ndarray = None
    kappa: np.ndarray = field(init=False)
    angle: np.ndarray = field(init=False)

    def __post_init__(self):
        self.kappa = (self.uv**2).sum(0)
        self.angle = 0.5 * np.arctan2(self.uv[1], self.uv[0])
        if self.row_mean is None:
            self.row_mean, self.row_sd = _mean_and_sd(self.rows)

    @property
    def vectors(self):
        """Orientation as complex numbers kappa * exp(2i a), the form in which orientations are averaged."""
        return self.kappa * np.exp(2j * self.angle)


def _mean_and_sd(p, normalised=False):
    """Mean and standard deviation per column; a column without probability gets an infinite standard deviation. With ``normalised``,
    the division by the sum, which is 1 up to rounding, is left out: the selection of nearly equal paths depends on this rounding."""
    y = np.arange(p.shape[1])[None, :, None]
    total = p.sum(1)
    divisor = 1.0 if normalised else np.maximum(total, 1e-30)
    mean = (p * y).sum(1) / divisor
    sd = np.sqrt((p * (y - mean[:, None]) ** 2).sum(1) / divisor)
    return mean, np.where(total > 0, sd, np.inf)


def vectors_to_uv(z):
    """Inverse of ``Prediction.vectors``."""
    a = np.angle(z)
    return (np.stack([np.cos(a), np.sin(a)]) * np.sqrt(np.abs(z))[None]).astype(np.float32)


# ---------------------------------------------------------------------------------------------- preparation
def half_precision(p):
    """Round probabilities to half precision. The network outputs for the submitted file were stored like this before pooling,
    and the rounding changes a few measurements visibly."""
    return p.astype(np.float16).astype(np.float32)


def resample_x(a, aspect):
    """Resample the last axis from W to W / aspect columns (linear interpolation)."""
    w = a.shape[-1]
    w_new = max(int(round(w / aspect)), 2)
    x = np.clip((np.arange(w_new) + 0.5) * (w / w_new) - 0.5, 0, w - 1)
    left = np.minimum(np.floor(x).astype(int), w - 2)
    f = (x - left).astype(a.dtype)
    return a[..., left] * (1 - f) + a[..., left + 1] * f


def valid_to_isotropic(valid, aspect):
    return valid if aspect == 1 else resample_x(valid.astype(np.float32), aspect) > 0.5


def to_isotropic(prediction, aspect):
    """Prediction with equal pixel size in x and y. ``aspect`` is (horizontal px per cm) / (vertical px per cm).

    The image is resampled along x, and each direction (cos a, sin a) becomes (cos a / aspect, sin a).
    """
    if aspect == 1:
        return prediction
    uv = resample_x(prediction.uv, aspect)
    a = 0.5 * np.arctan2(uv[1], uv[0])
    a = np.arctan2(np.sin(a), np.cos(a) / aspect)
    length = np.sqrt((uv**2).sum(0))
    uv = np.stack([length * np.cos(2 * a), length * np.sin(2 * a)]).astype(np.float32)
    return Prediction(uv, resample_x(prediction.rows, aspect))


def erode_valid(valid):
    """Valid pixels without a margin of 4 px at the padding, where the network output is unreliable."""
    if valid.all():
        return valid
    return binary_erosion(valid, structure=np.ones((3, 3), bool), iterations=PADDING_MARGIN_PX, border_value=1)


def mask_prediction(prediction, valid):
    """Prediction without confidence and edge probability outside the valid pixels."""
    if valid.all():
        return prediction
    rows = prediction.rows * valid[None]
    total = rows.sum(1, keepdims=True)
    rows = np.where(total > 0, rows / np.maximum(total, 1e-30), 0.0).astype(np.float32)
    return Prediction(prediction.uv * valid[None], rows, *_mean_and_sd(rows, normalised=True))


# ---------------------------------------------------------------------------------------------- aponeurosis edges
def confident_edges(prediction, valid, mm, first_limit=0):
    """Edge positions (2, W): the mean row, where its standard deviation is below a limit, else NaN. The limit is the first one in
    ``SD_LIMITS_MM`` that keeps ``MIN_EDGE_COLUMNS`` columns, or the last one. ``first_limit`` > 0 skips the strictest limits."""
    edges = np.full(prediction.row_mean.shape, np.nan)
    columns = valid.any(0)
    for k in range(2):
        for limit in SD_LIMITS_MM[first_limit:]:
            ok = columns & (prediction.row_sd[k] * mm < limit)
            if ok.sum() >= MIN_EDGE_COLUMNS:
                break
        edges[k, ok] = prediction.row_mean[k, ok]
    return edges


def edges_usable(edges):
    return (np.isfinite(edges).sum(1) >= 20).all()


class ExtendedEdge:
    """An edge as a function y(x), extended beyond its visible part by straight lines fitted to its last ``fit_px`` columns."""

    def __init__(self, edge, fit_px):
        x = np.nonzero(np.isfinite(edge))[0]
        self.first, self.last, self.x, self.y = x.min(), x.max(), x.astype(float), edge[x]
        n = max(3, int(round(fit_px)))
        self.left = self._fit(x <= self.first + n)
        self.right = self._fit(x >= self.last - n)

    def _fit(self, part):
        return np.polyfit(self.x[part], self.y[part], 1) if part.sum() >= 2 else np.array([0.0, float(self.y[part][0])])

    def __call__(self, x):
        x = np.asarray(x, float)
        y = np.interp(x, self.x, self.y)
        y = np.where(x < self.first, np.polyval(self.left, x), y)
        return np.where(x > self.last, np.polyval(self.right, x), y)

    def slope(self, x):
        x = np.asarray(x, float)
        inner = np.interp(x, self.x[1:], np.diff(self.y) / np.maximum(np.diff(self.x), 1e-9))
        return np.where(x < self.first, self.left[0], np.where(x > self.last, self.right[0], inner))


def line_hits_edge(point, direction, edge, max_px=3000.0, step=2.0):
    """Distance along ``direction`` from ``point`` to the first crossing with an ``ExtendedEdge`` (NaN if there is none)."""
    t = np.arange(0, max_px, step)
    f = point[1] + t * direction[1] - edge(point[0] + t * direction[0])
    s = np.sign(f)
    crossing = (s[1:] != s[:-1]) | (s[:-1] == 0)
    if not crossing.any():
        return np.nan
    i = crossing.argmax()
    return t[i] + (0 if f[i] == f[i + 1] else f[i] / (f[i] - f[i + 1])) * step


# ---------------------------------------------------------------------------------------------- angles and averages
def mean_angle(angle, weight):
    """Weighted mean of undirected angles (rad) and its resultant length in [0, 1] (1 = all angles equal)."""
    z = (weight * np.exp(2j * angle)).sum() / max(weight.sum(), 1e-9)
    return 0.5 * np.angle(z), np.abs(z)


def angle_between(a, b):
    """Acute angle between two undirected lines, in degrees (input in rad)."""
    return np.degrees(np.abs(np.angle(np.exp(2j * (a - b)))) / 2)


def weighted_median(v, w):
    """Weighted median, interpolated between the values."""
    v, w = np.asarray(v, float), np.clip(np.asarray(w, float), 0, None)
    order = np.argsort(v)
    v, w = v[order], w[order]
    if w.sum() <= 0:
        return float(np.median(v))
    c = np.cumsum(w)
    return float(np.interp(0.5 * c[-1], c - 0.5 * w, v))


def weighted_midmean(v, w):
    """Weighted mean of the values between the weighted quartiles. Unlike the median it has no jumps between clusters of values."""
    v, w = np.asarray(v, float), np.clip(np.asarray(w, float), 0, None)
    order = np.argsort(v)
    v, w = v[order], w[order]
    if w.sum() <= 0:
        return float(np.median(v))
    upper = np.cumsum(w / w.sum())
    lower = upper - w / w.sum()
    part = np.clip(np.minimum(upper, 0.75) - np.maximum(lower, 0.25), 0, None)
    return float((part * v).sum() / part.sum())
