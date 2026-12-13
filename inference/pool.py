"""The measurement pool: one column per algorithm and network, plus PA derived from MT and FL.

A pool has the values (images, 3 variables, columns) and two masks. ``ok`` marks the measurements that can be used: they did not fail
and lie strictly inside the published value ranges. ``active`` marks the variables for which a column takes part in the ensemble.
A column is inactive for variables that its algorithm does not measure, or takes unchanged from another column.
"""

from dataclasses import dataclass

import numpy as np

from measure import TEXTURE_NETWORKS
from settings import DIRECT_NETWORKS, LOWER, RESNET34_SETS, SEGMENTATION_NETWORKS, UPPER

# algorithm -> active for (PA, FL, MT)
DIRECT = {"local_tuned": (1, 1, 1), "local_basic": (1, 1, 1), "traced_basic": (1, 1, 0), "traced_whole": (1, 1, 1),
          "mixture": (1, 1, 0), "traced_long_lines": (0, 1, 0)}
SEGMENTATION = {"segments": (1, 1, 1), "segment_field": (1, 1, 1), "projection": (1, 1, 1)}
TEXTURE = {"texture": (1, 1, 0), "texture_multiscale": (1, 1, 0), "texture_video": (1, 1, 0)}
DERIVED = ("local_basic", "traced_basic", "traced_whole", "local_tuned", "mixture", "traced_long_lines", "segments", "segment_field", "projection")
ARC_NETWORKS = [n for n in DIRECT_NETWORKS if not n.startswith("resnet50")]
DL_TRACK = ("dl_track_vgg16_lines", "dl_track_ifss_lines", "dl_track_vgg16_geometry", "dl_track_ifss_geometry")


def column_table():
    """{column: active variables} of all measured columns, in two blocks. The derived columns are placed between them."""
    first = {f"{n}/{a}": use for n in DIRECT_NETWORKS for a, use in DIRECT.items()}
    first |= {f"{n}/{a}": use for n in SEGMENTATION_NETWORKS for a, use in SEGMENTATION.items()}
    first |= {f"{n}/{a}": use for n in TEXTURE_NETWORKS for a, use in TEXTURE.items()}
    second = {f"{n}/traced_long_fit": (0, 1, 0) for n in DIRECT_NETWORKS}
    second |= {"resnet34_recipe": (1, 1, 1)} | {f"resnet34_{s}": (0, 1, 1) for s in RESNET34_SETS}
    second |= {name: (1, 1, 1) for name in DL_TRACK}
    second |= {f"{n}/{a}": (0, 1, 0) for a in ("arc", "local_visible_edges") for n in ARC_NETWORKS}
    return first, second


def measured_columns():
    """Columns that are measured by our networks and DL_Track."""
    first, second = column_table()
    return [name for name in (*first, *second) if name in DL_TRACK or ("/" in name and not name.endswith("/texture_video"))]


@dataclass
class Pool:
    names: list
    values: np.ndarray  # (images, 3, columns), NaN where a measurement failed
    ok: np.ndarray
    active: np.ndarray  # (3, columns)


def video_median(values, videos):
    """Texture measurement (N, 3) with PA and FL replaced by their median over the frames of a video (label -1 = single image)."""
    out = values.copy()
    for video in np.unique(videos[videos >= 0]):
        frames = videos == video
        for t in (0, 1):
            seen = values[frames, t][np.isfinite(values[frames, t])]
            out[frames, t] = np.median(seen) if len(seen) else np.nan
    return out


def _median_of_ok(values, ok):
    return np.ma.median(np.ma.masked_array(values, ~ok), axis=-1).filled(np.nan)


def _usable(values):
    with np.errstate(invalid="ignore"):
        return np.isfinite(values) & (values > np.reshape(LOWER, (3, 1))) & (values < np.reshape(UPPER, (3, 1)))


def build_pool(measured, videos):
    """Pool from {column: (N, 3)} and the video label of each image."""
    measured = dict(measured)
    for network in TEXTURE_NETWORKS:
        measured[f"{network}/texture_video"] = video_median(measured[f"{network}/texture"], videos)
    first, second = column_table()
    values = np.stack([measured[name] for name in first], -1)
    ok = _usable(values)
    derived = {}
    for algorithm in DERIVED:  # fascicles that join parallel aponeuroses fulfil sin(PA) = MT / FL
        columns = [i for i, name in enumerate(first) if name.endswith("/" + algorithm)]
        fl, mt = (_median_of_ok(values[:, t, columns], ok[:, t, columns]) for t in (1, 2))
        pa = np.degrees(np.arcsin(np.clip(mt / fl, 0, 1)))
        derived[f"pa_from_lengths/{algorithm}"] = np.stack([pa, fl, mt], 1)
    values = np.concatenate([values, np.stack(list(derived.values()), -1), np.stack([measured[name] for name in second], -1)], -1)
    active = np.array([*first.values(), *[(1, 0, 0)] * len(derived), *second.values()], bool).T
    return Pool([*first, *derived, *second], values, _usable(values), active)
