"""Measurement of a reference annotation: two straight aponeuroses and curved fascicles.

An annotation describes an image by six numbers: the heights of both aponeuroses at the left and right border of the region of
interest (``sup_y_*`` and ``deep_y_*``, px), the angle between the fascicles and the deep aponeurosis (``pennation_deg``, the
sign gives the side) and the curvature of the fascicles (``fascicle_curvature_per_mm``). All fascicles of an image have the same
angle and curvature, so they are circular arcs of the same shape.

* MT is the mean vertical distance between the aponeuroses.
* PA is the absolute value of ``pennation_deg``.
* FL is the mean arc length of 100 fascicles. They start at regular distances on two thirds of the deep aponeurosis. The last
  third, on the side to which the fascicles lean, is left out because they would end far outside the image.

The geometry is computed with equal pixel size in both directions, i.e. x is divided by the pixel aspect.
"""

import numpy as np
import pandas as pd

from settings import REFERENCES, VARIABLES

STATE = ("sup_y_left", "sup_y_right", "deep_y_left", "deep_y_right", "pennation_deg", "fascicle_curvature_per_mm")
N_FASCICLES = 100
SEARCH_STEPS, BISECTIONS = 400, 45


def _height(y_left, y_right, left, right, x):
    return y_left + (y_right - y_left) / (right - left) * (x - left)


def arc_points(x0, y0, direction, curvature, s):
    """Points at arc length ``s`` (px) on arcs that start at (x0, y0) in the given direction (rad)."""
    half_turn = 0.5 * curvature * s
    chord = s * np.sinc(half_turn / np.pi)
    return x0 + chord * np.cos(direction + half_turn), y0 + chord * np.sin(direction + half_turn)


def fascicles(state, left, right, px_per_cm, x0):
    """Arcs that start on the deep aponeurosis at ``x0`` -> start heights, directions, curvature (1/px), lengths (px, NaN = no end)."""
    superficial = state["sup_y_left"], state["sup_y_right"], left, right
    deep = state["deep_y_left"], state["deep_y_right"], left, right
    y0 = _height(*deep, x0)
    angle = np.arctan((deep[1] - deep[0]) / (right - left)) + np.radians(state["pennation_deg"])
    direction = np.full(len(x0), angle + np.pi if np.sin(angle) > 0 else angle)  # upwards
    curvature = state["fascicle_curvature_per_mm"] * 10.0 / px_per_cm

    def above(s):
        x, y = arc_points(x0[:, None], y0[:, None], direction[:, None], curvature, s)
        return y <= _height(*superficial, x)

    # first crossing with the superficial aponeurosis: coarse search, then bisection
    s = np.linspace(0.0, 8.0 * (right - left), SEARCH_STEPS + 1)
    crossed = above(s[None])[:, 1:]
    first = np.argmax(crossed, axis=1) + 1
    low, high = s[first - 1], s[first]
    for _ in range(BISECTIONS):
        middle = 0.5 * (low + high)
        is_above = above(middle[:, None])[:, 0]
        low, high = np.where(is_above, low, middle), np.where(is_above, middle, high)
    return y0, direction, curvature, np.where(crossed.any(1), 0.5 * (low + high), np.nan)


def measure(state, left, right, px_per_cm, aspect):
    """PA (deg), FL (mm), MT (mm) of an annotation and the number of fascicles that reach the superficial aponeurosis."""
    left, right = left / aspect, right / aspect
    width = right - left
    x = np.linspace(left, right, 101)
    distance = _height(state["deep_y_left"], state["deep_y_right"], left, right, x) - _height(state["sup_y_left"], state["sup_y_right"], left, right, x)
    _, direction, _, _ = fascicles(state, left, right, px_per_cm, np.array([left + 0.5 * width]))
    start = left + width / 3.0 if np.cos(direction[0]) < 0.0 else left
    x0 = start + (np.arange(N_FASCICLES) + 0.5) / N_FASCICLES * 2.0 * width / 3.0
    length = fascicles(state, left, right, px_per_cm, x0)[3]
    reached = np.isfinite(length)
    fl = float(np.mean(length[reached])) * 10.0 / px_per_cm if reached.any() else np.nan
    return abs(float(state["pennation_deg"])), fl, float(np.mean(distance)) * 10.0 / px_per_cm, int(reached.sum())


def measure_reference(name, images):
    """Measurements (N, 3) of the annotation set ``name``, in the order of the image table ``images``."""
    states = pd.read_csv(REFERENCES / name / "annotation_state.csv", float_precision="round_trip").set_index("image_name")
    rows = []
    for image in images.itertuples():
        pa, fl, mt, _ = measure(states.loc[image.image_name], image.roi_left, image.roi_right, image.px_per_cm, image.pixel_aspect)
        rows.append((pa, fl, mt))
    values = np.array(rows)
    if not np.isfinite(values).all():
        raise ValueError(f"reference annotation {name}: no finite {VARIABLES} for {images.image_name[~np.isfinite(values).all(1)].tolist()}")
    return values
