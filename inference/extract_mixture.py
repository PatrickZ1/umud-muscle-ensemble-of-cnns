"""Mixture: a fixed weighted mean of local, traced and regional measurements of the same network, see ``WEIGHTS``.

The regional measurements replace the predicted field by its mean orientation in 5 x 4 regions of the muscle (``regions``),
which removes local errors, and then apply the local measurement. One uses the column-wise edges, the other the edge paths.
"""

import numpy as np

from edge_paths import PathConfig, edge_paths
from extract_local import TUNED, local_measurement
from regions import KAPPA_SCALE, MIN_REGION_PX, divide_muscle, fill

WINDOWS, DEPTH_RANGES = 5, ((0.08, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.92))
PATHS = PathConfig(slope_penalty=1.0, distance_penalty=3.0)
# NOTE: these weights were partially tuned to get this mixture extractor to get close to the best known submission file at the time of writing (this optimization was done by Claude and is not available any more).
WEIGHTS = {
    "pa": dict(local=0.696, region=0.073, traced_whole=0.23),
    "fl": dict(region_paths=0.072, region=0.522, traced_half=0.126, traced_whole=0.281),
    "mt": dict(local=1.0),
}


def _mean_field(z, edges, valid):
    """Orientation field with the mean orientation of each region; its confidence is the agreement within the region."""
    regions = divide_muscle(edges, valid, WINDOWS, DEPTH_RANGES)
    if regions is None:
        return None
    values = np.zeros((WINDOWS, len(DEPTH_RANGES)), complex)
    for i, cells in enumerate(regions.pixels):
        for j, pixels in enumerate(cells):
            if len(pixels[0]) >= MIN_REGION_PX:
                part = z[pixels]
                values[i, j] = KAPPA_SCALE * part.sum() / max(np.abs(part).sum(), 1e-12)
    return fill(values, regions, valid)


def mixture(prediction, edges, valid, mm, local, traced_half, traced_whole):
    """Combine the measurements (dicts with pa, fl, mt). A missing regional value is left out of the weighted mean."""
    evidence = prediction.rows / np.maximum(prediction.rows.max(axis=1, keepdims=True), 1e-12)
    z = prediction.vectors * valid
    parts = dict(local=local, traced_half=traced_half, traced_whole=traced_whole)
    for name, e in (("region", edges), ("region_paths", edge_paths(evidence, valid, mm, PATHS)[0])):
        field = _mean_field(z, e, valid)
        if field is not None:
            parts[name] = local_measurement(0.5 * np.angle(field), np.abs(field), e, valid, mm, TUNED)
    out = {}
    for variable, weights in WEIGHTS.items():
        values = {name: parts.get(name, {}).get(variable, np.nan) for name in weights}
        used = {name: w for name, w in weights.items() if np.isfinite(values[name])}
        out[variable] = sum(w * values[name] for name, w in used.items()) / sum(used.values()) if used else np.nan
    return out
