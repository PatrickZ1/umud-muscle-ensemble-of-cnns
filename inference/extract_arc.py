"""Curved fascicles: fit one family of circular arcs to the predicted orientation field and measure its length.

The aponeuroses are the straight lines of the local measurement. All fascicles leave the lower line at the same angle rho and have
the same curvature c. Along such an arc the angle to the lower line depends only on the height v above it:

    cos(alpha(v)) = cos(rho) - c v

so the whole field in the muscle is described by the two numbers rho and c. They are found by a robust least-squares fit, and
FL is the mean arc length between the two lines, computed as for the reference annotations (``annotation.measure``).
"""

import numpy as np
from scipy.optimize import least_squares

from annotation import measure

MARGIN_MM = 1.0  # distance to the aponeuroses
PIXEL_STEP = 2
MIN_PIXELS = 400
MAX_BEND_DEG = 45.0  # limit of the change of direction along a fascicle
RESIDUAL_SCALE = 0.3
MIN_ARCS = 50  # of 100 that have to reach the upper aponeurosis


def arc_length(prediction, lines, valid, mm, left, right):
    """FL (mm) from an orientation field and the straight aponeuroses ``lines`` (slope, intercept), NaN if the fit fails.

    ``left`` and ``right`` are the image borders in pixels (without padding), between which the arcs start."""
    if lines is None:
        return np.nan
    h, w = valid.shape
    (slope_u, intercept_u), (slope_l, intercept_l) = lines
    y, x = np.mgrid[0:h:PIXEL_STEP, 0:w:PIXEL_STEP]
    upper, lower = slope_u * x + intercept_u, slope_l * x + intercept_l
    kappa = (prediction.kappa * valid)[::PIXEL_STEP, ::PIXEL_STEP]
    margin = MARGIN_MM / mm
    used = valid[::PIXEL_STEP, ::PIXEL_STEP] & (y > upper + margin) & (y < lower - margin) & (kappa > 0)
    if used.sum() < MIN_PIXELS:
        return np.nan
    base = np.arctan(slope_l)
    height = (lower - y)[used] * np.cos(base)
    observed = prediction.angle[::PIXEL_STEP, ::PIXEL_STEP][used]
    weight = np.minimum(kappa[used], np.quantile(kappa[used], 0.99))
    weight = np.sqrt(weight / weight.mean())

    def residuals(p):
        alpha = np.arccos(np.clip(np.cos(p[0]) - p[1] * height, -1.0, 1.0))
        return weight * np.sin(observed - (base - alpha))

    start_angles = np.radians(np.arange(3.0, 177.0 + 1e-9, 1.0))  # best straight fascicles as the start of the fit
    start = start_angles[int(np.argmin([np.sum(residuals((a, 0.0)) ** 2) for a in start_angles]))]
    thickness = np.mean(height) * 2.0  # the points are spread evenly over the height of the muscle
    limit = np.radians(MAX_BEND_DEG) * max(np.sin(start), 0.2) / max(thickness, 1.0)
    fit = least_squares(residuals, (start, 0.0), loss="soft_l1", f_scale=RESIDUAL_SCALE,
                        bounds=([np.radians(1.0), -limit], [np.radians(179.0), limit]))
    if not fit.success:
        return np.nan
    rho, curvature = np.degrees(fit.x[0]), fit.x[1]
    state = dict(sup_y_left=slope_u * left + intercept_u, sup_y_right=slope_u * right + intercept_u,
                 deep_y_left=slope_l * left + intercept_l, deep_y_right=slope_l * right + intercept_l,
                 pennation_deg=-rho if rho <= 90.0 else 180.0 - rho, fascicle_curvature_per_mm=-curvature / mm)
    _, fl, _, n_arcs = measure(state, left, right, px_per_cm=10.0 / mm, aspect=1.0)
    return fl if n_arcs >= MIN_ARCS else np.nan
