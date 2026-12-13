"""Public ResNet-34 U-Nets for aponeuroses and fascicles, with the geometric measurement of a public Kaggle notebook.

The measurement code is adapted from the notebook "trying-some-stuff-with-ultrasound-geometry" (Apache-2.0), which builds on
"UMUD two U-Nets + texture angle" by Mawra Musawwar. Further parts come from watehell (scale, geometry, the pair of networks),
Rishabh Bafna (training recipe) and auriclee (depth limits in ``_pa_at_insertion``). THIRD_PARTY.md lists sources and licences.

Changes: the scale and the pixel aspect come from our image table, not from text recognition. A failed measurement is NaN. Each
pair of networks (``settings.RESNET34_SETS``) also gives a measurement without the factors that the notebook applies at the end.
All lengths here are in mm, with separate pixel sizes in x and y.
"""

import cv2
import numpy as np
import torch
from PIL import Image

from geometry import half_precision
from settings import LOWER, RESNET34_SETS, UPPER

PERCENTILES, INSERTION_DEPTH = (15, 85), 0.9
# constants of the published recipe
LENGTH_FACTOR, TEXTURE_SHARE, GEOMETRIC_SHARE = 0.9, 0.5, 0.25


# ---------------------------------------------------------------------------------------------- networks
def load_networks(paths, device):
    """(network, input size) for the aponeurosis and the fascicle network of one set."""
    import segmentation_models_pytorch as smp

    out = []
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        network = smp.Unet(checkpoint["encoder"], encoder_weights=None, in_channels=1, classes=1)
        network.load_state_dict({k: v.float() for k, v in checkpoint["state"].items()})
        out.append((network.to(device).eval(), tuple(checkpoint["size"])))
    return out


def read_grey(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


@torch.no_grad()
def predict_maps(networks, path, name, device):
    """Probability maps of aponeuroses and fascicles, averaged over the image and its mirror image."""
    # grey values as in the notebook: the pair was used with OpenCV, the five folds with Pillow
    grey = read_grey(path) if name == "pair" else np.asarray(Image.open(path).convert("L"))
    maps = []
    for network, (height, width) in networks:
        x = cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = torch.from_numpy(x)[None, None].to(device)
        p = (torch.sigmoid(network(x)) + torch.sigmoid(network(x.flip(-1))).flip(-1)) / 2
        maps.append(half_precision(p[0, 0].cpu().numpy()))
    return maps


# ---------------------------------------------------------------------------------------------- geometry
def _components(mask):
    """Connected parts of a mask: (pixel mask, width, number of pixels)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(labels == i, stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]


def find_aponeuroses(p, mm_x, mm_y, threshold=0.5, merge_mm=4.0, min_gap_mm=6.0, min_extent=0.35):
    """The two uppermost long bands -> list of two dicts, or None.

    ``fit`` holds quadratic (short bands: linear) functions y(x) of the centre line and of the upper and lower border."""
    parts = []
    for mask, width, _ in _components(p > threshold):
        if width < 0.03 * p.shape[1]:
            continue
        ys, xs = np.nonzero(mask)
        columns = np.unique(xs)
        rows = [ys[xs == c] for c in columns]
        parts.append(dict(x=columns * mm_x, centre=np.array([np.average(r, weights=p[r, c]) for r, c in zip(rows, columns)]) * mm_y,
                          top=np.array([r.min() - 0.5 for r in rows]) * mm_y, bottom=np.array([r.max() + 0.5 for r in rows]) * mm_y))
    if not parts:
        return None
    middle = np.median(np.concatenate([part["x"] for part in parts]))
    depths = [np.polyval(np.polyfit(b["x"], b["centre"], 1), middle) if len(b["x"]) > 1 else b["centre"].mean() for b in parts]
    bands = []
    for i in np.argsort(depths):
        if bands and depths[i] - bands[-1]["depth"] < merge_mm:
            for key in ("x", "centre", "top", "bottom"):
                bands[-1][key] = np.concatenate([bands[-1][key], parts[i][key]])
        else:
            bands.append(dict(depth=depths[i], **parts[i]))
    longest = max(np.ptp(b["x"]) for b in bands)
    found = []
    for band in bands:
        if np.ptp(band["x"]) < min_extent * longest or (found and band["depth"] - found[-1]["depth"] < min_gap_mm):
            continue
        degree = 2 if np.ptp(band["x"]) > 15 else 1
        band["fit"] = {key: np.polyfit(band["x"], band[key], degree) for key in ("centre", "top", "bottom")}
        band["left"], band["right"] = band["x"].min(), band["x"].max()
        found.append(band)
        if len(found) == 2:
            return found
    return None


def _thickness(upper, lower):
    """Mean distance of the centre lines at three positions, minus half of both band thicknesses."""
    left, right = max(upper["left"], lower["left"]), min(upper["right"], lower["right"])
    if right - left < 3:
        left, right = min(upper["left"], lower["left"]), max(upper["right"], lower["right"])
    x = left + np.array((0.2, 0.5, 0.8)) * (right - left)
    bands = sum(np.median(b["bottom"] - b["top"]) for b in (upper, lower))
    return float(np.mean(np.polyval(lower["fit"]["centre"], x) - np.polyval(upper["fit"]["centre"], x) - bands / 2))


def _slope_angle(fit, x):
    return float(np.degrees(np.arctan(np.polyval(np.polyder(fit), x))))


def _line_end(x0, y0, angle, fit):
    """Intersection of the line through (x0, y0) with the curve, the one nearest to x0."""
    slope = np.tan(np.radians(angle))
    difference = np.array(fit, float)
    difference[-1] -= y0 - slope * x0
    difference[-2] -= slope
    roots = np.roots(difference)
    roots = roots[np.isreal(roots)].real
    if len(roots) == 0:
        return None
    x = roots[np.argmin(np.abs(roots - x0))]
    return np.array([x, y0 + slope * (x - x0)])


def _weighted_median(v, w):
    order = np.argsort(v)
    c = np.cumsum(w[order])
    return float(v[order][np.searchsorted(c, c[-1] / 2)])


def _find_fascicles(p, upper, lower, mm_x, mm_y, threshold=0.5, min_length_mm=4.0):
    """Thin connected parts between the aponeuroses -> rows (relative depth, PA, visible length, length between the aponeuroses)."""
    rows = []
    for mask, _, area in _components(p > threshold):
        if area < 6:
            continue
        ys, xs = np.nonzero(mask)
        points = np.stack([xs * mm_x, ys * mm_y], 1)
        x0, y0 = points.mean(0)
        _, spread, axes = np.linalg.svd(points - (x0, y0), full_matrices=False)
        length = np.ptp((points - (x0, y0)) @ axes[0])
        if length < min_length_mm or spread[0] < 3 * (spread[1] + 1e-6):
            continue
        angle = (np.degrees(np.arctan2(axes[0][1], axes[0][0])) + 90) % 180 - 90
        y_upper, y_lower = np.polyval(upper["fit"]["centre"], x0), np.polyval(lower["fit"]["centre"], x0)
        if not y_upper - 2 < y0 < y_lower + 2:
            continue
        pa = abs((angle - _slope_angle(lower["fit"]["centre"], np.clip(x0, lower["left"], lower["right"])) + 90) % 180 - 90)
        if not 2 < pa < 60:
            continue
        ends = [_line_end(x0, y0, angle, band["fit"]["centre"]) for band in (upper, lower)]
        fl = np.nan if any(e is None for e in ends) else np.linalg.norm(ends[0] - ends[1])
        rows.append(((y0 - y_upper) / max(y_lower - y_upper, 1e-6), pa, length, fl))
    return np.array(rows).reshape(-1, 4)


def _pa_at_insertion(fascicles):
    """PA near the lower aponeurosis from a linear fit of PA against depth, inside the range of observed depths; else None."""
    depth, pa, length = fascicles[:, 0], fascicles[:, 1], fascicles[:, 2]
    if len(fascicles) < 5 or np.ptp(depth) < 0.2:
        return None
    at = float(np.clip(INSERTION_DEPTH, *np.percentile(depth, PERCENTILES)))
    return float(np.polyval(np.polyfit(depth, pa, 1, w=np.sqrt(length)), at))


def measure_maps(p_aponeurosis, p_fascicle, mm_x, mm_y, threshold=0.5):
    """Measure one image -> dict(pa, fl, mt, fascicles, aponeuroses)."""
    out = dict(pa=np.nan, fl=np.nan, mt=np.nan, fascicles=np.zeros((0, 4)), aponeuroses=find_aponeuroses(p_aponeurosis, mm_x, mm_y, threshold))
    if out["aponeuroses"] is None:
        return out
    out["mt"] = _thickness(*out["aponeuroses"])
    out["fascicles"] = f = _find_fascicles(p_fascicle, *out["aponeuroses"], mm_x, mm_y)
    if len(f) == 0:
        return out
    pa = _pa_at_insertion(f)
    out["pa"] = pa if pa is not None else _weighted_median(f[:, 1], f[:, 2])
    good = np.isfinite(f[:, 3]) & (f[:, 3] > 10) & (f[:, 3] < 300)
    if good.any():
        out["fl"] = _weighted_median(f[good, 3], f[good, 2])
    else:
        out["fl"] = out["mt"] / np.sin(np.radians(max(out["pa"], 3.0)))
    return out


def texture_pa(grey, px_per_mm_x, px_per_mm_y, aponeuroses, px_per_mm=4.0):
    """PA from the direction of the lines in the lower half of the muscle, found as in ``regions.projection_angle`` (NaN if it fails)."""
    upper, lower = aponeuroses
    height, width = grey.shape
    size = max(int(width * px_per_mm / px_per_mm_x), 8), max(int(height * px_per_mm / px_per_mm_y), 8)
    image = cv2.resize(grey, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    image = image - cv2.GaussianBlur(image, (0, 0), 2.0 * px_per_mm)
    x = (np.arange(image.shape[1]) + 0.5) / px_per_mm
    y = (np.arange(image.shape[0])[:, None] + 0.5) / px_per_mm
    left, right = max(upper["left"], lower["left"]), min(upper["right"], lower["right"])
    top, bottom = np.polyval(upper["fit"]["bottom"], x) + 1.0, np.polyval(lower["fit"]["top"], x) - 1.0
    region = (y >= top + 0.45 * (bottom - top)) & (y <= top + 0.92 * (bottom - top)) & (x >= left) & (x <= right) & (bottom > top)
    if region.sum() < 400:
        return np.nan
    rows, cols = np.nonzero(region)
    v = image[rows, cols]
    v = (v - v.mean()) / (v.std() + 1e-6)
    best, best_angle = -1, np.nan
    for angle in np.arange(-50, 50.5, 0.5):
        if abs(angle) < 4.0:
            continue
        line = np.round(-cols * np.sin(np.radians(angle)) + rows * np.cos(np.radians(angle))).astype(np.int64)
        line -= line.min()
        count, total = np.bincount(line), np.bincount(line, weights=v)
        used = count >= 15
        if used.sum() < 5:
            continue
        score = float(np.average((total[used] / count[used]) ** 2, weights=count[used]))
        if score > best:
            best, best_angle = score, angle
    centre = np.clip((left + right) / 2, lower["left"], lower["right"])
    return abs((best_angle - _slope_angle(lower["fit"]["centre"], centre) + 90) % 180 - 90)


def measure_image_maps(p_aponeurosis, p_fascicle, grey, px_per_cm, aspect):
    """Measurement of one image by one set of networks, as plain numbers and lists."""
    px_per_mm_y = px_per_cm / 10
    px_per_mm_x = aspect * px_per_mm_y
    height, width = p_aponeurosis.shape
    m = measure_maps(p_aponeurosis, p_fascicle, grey.shape[1] / width / px_per_mm_x, grey.shape[0] / height / px_per_mm_y)
    texture = np.nan if m["aponeuroses"] is None else texture_pa(grey, px_per_mm_x, px_per_mm_y, m["aponeuroses"])
    return dict(pa=m["pa"], fl=m["fl"], mt=m["mt"], texture_pa=float(texture), fascicles=m["fascicles"].tolist())


# ---------------------------------------------------------------------------------------------- frames of one video
def video_groups(paths, max_distance=12, n=16):
    """Group label per image. Near-identical images (difference hashes that differ in at most 12 of 256 bits) share a label."""
    hashes = []
    for path in paths:
        small = cv2.resize(read_grey(path), (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
        hashes.append((small[:, 1:] > small[:, :-1]).ravel())
    hashes, labels = np.array(hashes), np.arange(len(paths))
    for i in range(len(paths)):
        close = labels[(hashes != hashes[i]).sum(1) <= max_distance]
        labels[np.isin(labels, close)] = close.min()
    return labels


def combine(records, groups):
    """Final columns from ``records[set][image]``: {column: (N, 3)} with one column per set and the published recipe,
    which averages the pair of networks with the mean of the five folds.

    PA uses the fascicles of all frames of a video together, so other images can affect it. The recipe has no value where one of
    the sets failed or left the published ranges."""
    columns, recipe = {}, {}
    for name in RESNET34_SETS:
        r = records[name]
        pa, fl, mt, texture = (np.array([image[key] for image in r], float) for key in ("pa", "fl", "mt", "texture_pa"))
        failed = ~np.isfinite(pa)  # no aponeuroses or no fascicles
        for g in np.unique(groups):
            frames = np.flatnonzero(groups == g)
            pooled = _pa_at_insertion(np.concatenate([np.reshape(r[i]["fascicles"], (-1, 4)) for i in frames]))
            if pooled is not None:
                pa[frames] = pooled
            seen = texture[frames][np.isfinite(texture[frames])]
            texture[frames] = np.median(seen) if len(seen) else np.nan
        values = np.stack([pa, fl, mt], 1)
        values[failed] = np.nan
        columns[f"resnet34_{name}"] = values
        pa = np.where(np.isfinite(texture), (1 - TEXTURE_SHARE) * pa + TEXTURE_SHARE * texture, pa)
        geometric = mt / np.sin(np.radians(np.clip(pa, LOWER[0], UPPER[0])))
        fl = (1 - GEOMETRIC_SHARE) * LENGTH_FACTOR * fl + GEOMETRIC_SHARE * geometric
        values = np.stack([pa, fl, mt], 1)
        values[failed] = np.nan
        with np.errstate(invalid="ignore"):  # a value outside the published ranges counts as failed
            values[(values < LOWER) | (values > UPPER)] = np.nan
        recipe[name] = values
    folds = np.mean([recipe[name] for name in RESNET34_SETS if name != "pair"], 0)
    columns["resnet34_recipe"] = 0.5 * recipe["pair"] + 0.5 * folds
    return columns
