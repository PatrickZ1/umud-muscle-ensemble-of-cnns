"""The ensemble: a weighted mean of the pool columns with a linear correction per device group, fitted to reference values.

For one variable with the measurements x_m of an image, the weights w_m >= 0 (sum 1) and the group g of the image,

    mix = sum_m w_m x_m / sum_m w_m        (sums over the usable measurements of this image)
    y   = c + s_g (mix - c) + r_g          (slope s_g >= 0 and offset r_g of the group, c = mean of the pool)

Every active column also has the fixed weight ``SMALL_WEIGHT``. It has no visible effect, except for an image where all measurements
with a fitted weight failed: this image gets the mean of its other active measurements.

The fit minimises the mean absolute error to the reference, the score of the challenge, over w, s and r. The absolute value is
smoothed with a narrow normal distribution, so the error has a second derivative and Gauss-Newton steps are possible. Each
step is a linear least-squares problem with bounds. The three variables are fitted independently.
"""

import json

import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import lsq_linear
from scipy.special import erf
from threadpoolctl import threadpool_limits

from pool import Pool
from settings import GROUPS, LOWER, SCORE_WEIGHTS, UPPER, VARIABLES

SMALL_WEIGHT = 1e-6
SMOOTHING = (0.15, 0.6, 0.09)  # standard deviation of the smoothing (deg, mm, mm)
MAX_STEPS, TOLERANCE, BOUND = 200, 1e-13, 1e3


def group_index(groups):
    """Group letters -> index, -1 for an unknown group."""
    return np.array([GROUPS.index(g) if g in GROUPS else -1 for g in groups])


def read_measurements(path):
    """Table with PA, FL and MT of images, in the format of the predictions -> DataFrame with the image names as index."""
    table = pd.read_csv(path, float_precision="round_trip", dtype={"image_id": str})
    missing = [column for column in ("image_id", *VARIABLES) if column not in table.columns]
    if missing:
        raise ValueError(f"column {', '.join(missing)} is missing")
    if table.image_id.duplicated().any():
        raise ValueError(f"several rows for {', '.join(sorted(set(table.image_id[table.image_id.duplicated()])))}")
    return table.set_index("image_id")[list(VARIABLES)].astype(float)


def score_distance(a, b):
    """Challenge score between two predictions (N, 3)."""
    return float((np.abs(a - b) * SCORE_WEIGHTS).sum(1).mean())


# ---------------------------------------------------------------------------------------------- fit
def _error_function(s):
    """E|d + e| for normal e with standard deviation s, as a cubic spline in d with knots at distance s.

    The submitted file was fitted with this interpolation. The closed form leads to slightly different weights."""
    d = s * np.arange(-200, 201)
    slope = erf(d / (s * np.sqrt(2)))
    return CubicHermiteSpline(d, s * np.sqrt(2 / np.pi) * np.exp(-0.5 * (d / s) ** 2) + d * slope, slope)


def _predict(x, values, ok, active, group, centre):
    """Prediction for the parameters x = (weights, slopes, offsets) and its Jacobian."""
    n, g = values.shape[1], len(GROUPS)
    weights, slopes, offsets = x[:n], x[n : n + g], x[n + g :]
    share = weights / weights.sum()
    w = (share + SMALL_WEIGHT * active) * ok
    total = w.sum(1)
    mix = (w * values).sum(1) / total
    d_share = ok * (values - mix[:, None]) / total[:, None]
    d_weights = (d_share - d_share @ share[:, None]) / weights.sum()
    member = np.eye(g)[group]
    y = centre + slopes[group] * (mix - centre) + offsets[group]
    return y, np.hstack([slopes[group][:, None] * d_weights, member * (mix - centre)[:, None], member])


def _fit_variable(reference, values, ok, active, group, centre, smoothing):
    n, g = values.shape[1], len(GROUPS)
    values = np.where(ok, values, 0.0)
    low = np.r_[np.zeros(n + g), np.full(g, -BOUND)]
    high = np.r_[np.where(active, BOUND, 0.0), np.full(2 * g, BOUND)]
    free = high > low
    error = _error_function(smoothing)

    def evaluate(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            y, jacobian = _predict(x, values, ok, active, group, centre)
        d = np.clip(y - reference, error.x[0], error.x[-1])
        slope = error(d, 1)
        loss = (error(d) + slope * (y - reference - d)).sum()  # linear outside the knots
        return (loss if np.isfinite(loss) else np.inf), jacobian, slope, np.maximum(error(d, 2), 0)

    x = np.r_[active / active.sum(), np.ones(g), np.zeros(g)]
    loss, jacobian, slope, curvature = evaluate(x)
    for _ in range(MAX_STEPS):
        root = np.sqrt(np.maximum(curvature, 1e-6 * np.median(np.abs(slope)) + 1e-12))
        a, b = jacobian[:, free] * root[:, None], -slope / root
        damping, accepted = 0.0, False  # damping is only needed if no step length lowers the loss
        while not accepted and damping < 1e6:
            extra = np.sqrt(damping) * np.diag(np.sqrt((a**2).sum(0)) + 1e-12)[: free.sum() if damping else 0]
            step = np.zeros(len(x))
            step[free] = lsq_linear(np.vstack([a, extra]), np.r_[b, np.zeros(len(extra))], bounds=(low[free] - x[free], high[free] - x[free]), method="bvls", max_iter=500).x
            for length in 0.5 ** np.arange(8):
                candidate = np.clip(x + length * step, low, high)
                result = evaluate(candidate)
                if result[0] <= loss:
                    accepted = True
                    break
            damping = max(1e-4, 10 * damping)
        if not accepted:
            break
        gain = loss - result[0]
        x, (loss, jacobian, slope, curvature) = candidate, result
        if gain < TOLERANCE * max(1.0, loss) * (1.0 if length == 1.0 else 1e-3):
            break
    return x[:n] / x[:n].sum(), x[n : n + g], x[n + g :]


def without_measurement(pool):
    """(N, 3), True where no active measurement of an image is usable."""
    return ~(pool.ok & pool.active).any(-1)


def fit_ensemble(reference, pool, groups):
    """Fit to the reference values (N, 3) -> ensemble that can be stored as JSON. Every image needs a known group. An image without a usable
    measurement of a variable is left out of the fit of this variable."""
    group = group_index(groups)
    if (group < 0).any():
        raise ValueError("the fit needs the group of every image")
    left_out = without_measurement(pool)
    ensemble = {"columns": pool.names, "groups": list(GROUPS), "variables": {}}
    with threadpool_limits(1):  # the matrices are small; several threads only slow the fit down
        for t, variable in enumerate(VARIABLES):
            values, ok, active = pool.values[:, t], pool.ok[:, t], pool.active[t]
            centre = float(values[ok].mean())
            data = reference[:, t], values, ok, group
            if left_out[:, t].any():
                data = [a[~left_out[:, t]] for a in data]
            weights, slopes, offsets = _fit_variable(data[0], data[1], data[2], active, data[3], centre, SMOOTHING[t])
            ensemble["variables"][variable] = dict(centre=centre, slopes=slopes.tolist(), offsets=offsets.tolist(),
                                                   weights={name: float(w) for name, w in zip(pool.names, weights) if w > 0})
    return ensemble


# ---------------------------------------------------------------------------------------------- application
def select_columns(pool, ensemble):
    """The pool with exactly the columns of a stored ensemble, so that networks and algorithms that were added later do not affect it."""
    if pool.names == ensemble["columns"]:
        return pool
    missing = [name for name in ensemble["columns"] if name not in pool.names]
    if missing:
        raise ValueError(f"the ensemble needs measurements that do not exist any more: {', '.join(missing)}")
    index = [pool.names.index(name) for name in ensemble["columns"]]
    values, ok, active = (np.take(a, index, axis=-1) for a in (pool.values, pool.ok, pool.active))
    return Pool(list(ensemble["columns"]), values, ok, active)


def apply_ensemble(ensemble, pool, groups):
    """Prediction (N, 3), limited to the published ranges. An image of an unknown group gets the mean slope and the mean offset of
    all groups. A value is NaN if no active measurement of the image is usable."""
    if ensemble["columns"] != pool.names:
        raise ValueError("the stored ensemble belongs to another set of columns")
    group, out = group_index(groups), []
    for t, variable in enumerate(VARIABLES):
        part = ensemble["variables"][variable]
        slopes, offsets = (np.r_[part[key], np.mean(part[key])] for key in ("slopes", "offsets"))  # index -1 = the mean
        weights = np.array([part["weights"].get(name, 0.0) for name in pool.names]) + SMALL_WEIGHT * pool.active[t]
        w = weights * pool.ok[:, t]
        total = w.sum(1)
        mix = np.full(len(total), np.nan)
        np.divide((w * np.where(pool.ok[:, t], pool.values[:, t], 0.0)).sum(1), total, out=mix, where=total > 0)
        out.append(np.clip(part["centre"] + slopes[group] * (mix - part["centre"]) + offsets[group], LOWER[t], UPPER[t]))
    return np.stack(out, 1)


def fitted_weight_share(ensemble, pool):
    """Part of the fitted weights that belongs to usable measurements, for every image and variable (N, 3)."""
    weights = np.array([[ensemble["variables"][v]["weights"].get(name, 0.0) for name in pool.names] for v in VARIABLES])
    return (weights * pool.ok).sum(-1) / weights.sum(-1)


def save_ensemble(ensemble, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(ensemble, indent=1))
    temporary.replace(path)


def load_ensemble(path):
    return json.loads(path.read_text())


def compare_ensembles(a, b):
    """{variable: (moved weight, columns of a, columns of b, common columns)}. The moved weight is the part of the total weight that b
    gives to other columns than a."""
    result = {}
    for variable in VARIABLES:
        u, v = (np.array([ensemble["variables"][variable]["weights"].get(name, 0.0) for name in a["columns"]]) for ensemble in (a, b))
        result[variable] = (np.abs(u / u.sum() - v / v.sum()).sum() / 2, (u > 0).sum(), (v > 0).sum(), ((u > 0) & (v > 0)).sum())
    return result
