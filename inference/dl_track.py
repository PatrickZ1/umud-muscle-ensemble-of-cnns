"""Pretrained networks of DL_Track_US (Ritsche et al.) with two measurements of their probability maps.

The networks are the published ones, converted from Keras to ONNX without other changes; images are prepared as in DL_Track_US
(Apache-2.0, see THIRD_PARTY.md). One aponeurosis network is combined with two fascicle networks. "lines" is our version of
the measurement of DL_Track_US, "geometry" the measurement of ``public_resnet34``. Both use our scale and pixel aspect.

The networks find every aponeurosis in the image, also those of neighbouring muscles. The muscle to measure is the pair of
neighbouring bands with the highest mean fascicle probability between them. If a second pair comes close, or a further
band lies between the chosen ones, the image counts as ambiguous and the measurement fails.
"""

import cv2
import numpy as np
from scipy.signal import savgol_filter
from skimage.filters import threshold_otsu
from skimage.transform import resize

from geometry import half_precision
from public_resnet34 import measure_maps
from settings import DL_TRACK_APONEUROSIS, DL_TRACK_FASCICLE

SIZE = 512
MIN_BAND_POINTS, BAND_GAP_PX = 600, 60  # contour length of an aponeurosis; vertical distance between separate ones
MIN_THICKNESS_MM = 8.0
AMBIGUITY = 0.67  # second best pair relative to the best
MIN_OBSTACLE_WIDTH = 0.4  # of the image width
MIN_CONTOUR_POINTS, MIN_ELONGATION = 40, 2.0  # fascicles
MIN_INSIDE, INSIDE_MARGIN_MM = 0.8, 0.5  # part of a fascicle that has to lie between the aponeuroses
FASCICLE_AREA = 0.10  # "geometry": the brightest part of the muscle that counts as fascicles
MAX_LENGTH_NOISE = 0.25  # accepted relative uncertainty of FL caused by the scatter of PA


# ---------------------------------------------------------------------------------------------- networks
def load_networks(folder, threads=4):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    files = {"aponeurosis": DL_TRACK_APONEUROSIS, **DL_TRACK_FASCICLE}
    return {name: onnxruntime.InferenceSession(str(folder / f"{file}.onnx"), options, providers=["CPUExecutionProvider"]) for name, file in files.items()}


def predict_map(network, path):
    """Probability map (512, 512), averaged over the image and its mirror image."""
    image, total = cv2.imread(str(path), cv2.IMREAD_COLOR), 0.0
    sequence_input = len(network.get_inputs()[0].shape) == 5
    for mirrored in (False, True):
        x = np.ascontiguousarray(image[:, ::-1] if mirrored else image)
        if sequence_input:  # this network expects three grey video frames; the image is repeated and the middle frame is used
            x = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = np.repeat(x[None, None, :, :, None], 3, axis=1)
        else:
            x = (resize(x.astype(np.float32)[None], (1, SIZE, SIZE, 3), mode="constant", preserve_range=True) / 255.0).astype(np.float32)
        y = network.run(None, {network.get_inputs()[0].name: x})[0]
        p = np.clip(y[0, 1, :, :, 0], 0, 1) if sequence_input else y[0, :, :, 0]
        total = total + half_precision(p[:, ::-1] if mirrored else p)
    return (total / 2).astype(np.float32)


# ---------------------------------------------------------------------------------------------- aponeuroses
def _find_bands(mask):
    """Long contours grouped by depth -> list of (columns, upper border, lower border, contours) from top to bottom."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted((c[:, 0, :] for c in contours if len(c) > MIN_BAND_POINTS), key=lambda c: c[:, 1].mean())
    groups = []
    for c in contours:
        if groups and c[:, 1].mean() - np.mean([g[:, 1].mean() for g in groups[-1]]) <= BAND_GAP_PX:
            groups[-1].append(c)
        else:
            groups.append([c])
    bands = []
    for group in groups:
        x, y = np.concatenate(group).T
        columns = np.unique(x)
        bands.append((columns, np.array([y[x == c].min() for c in columns], float), np.array([y[x == c].max() for c in columns], float), group))
    return bands


def _fit_line(columns, rows, scale):
    """Smoothed border -> straight line in mm: (slope, intercept, left end, right end)."""
    window = min(101, len(rows) // 2 * 2 - 1)
    if window >= 5:
        rows = savgol_filter(rows, window, 3)
    slope, intercept = np.polyfit(columns / scale[0], rows / scale[1], 1)
    return slope, intercept, columns.min() / scale[0], columns.max() / scale[0]


def _between(upper, lower, shape, scale, margin=0.0):
    x, y = np.arange(shape[1])[None, :] / scale[0], np.arange(shape[0])[:, None] / scale[1]
    return (y > upper[0] * x + upper[1] + margin) & (y < lower[0] * x + lower[1] - margin)


def find_muscle(p_aponeurosis, p_fascicle, scale, roi):
    """(upper line, lower line, mask of the two bands, ambiguous) or None. ``scale`` is (px per mm in x, in y).

    Without a suitable pair the lines are None and the mask has all bands; "geometry" then searches for the aponeuroses itself."""
    if p_aponeurosis.max() <= p_aponeurosis.min():
        return None
    mask = p_aponeurosis > threshold_otsu(p_aponeurosis)
    bands = _find_bands(mask)
    inside = np.zeros(mask.shape, bool)
    left, top, right, bottom = roi
    inside[top:bottom, left:right] = True
    pairs, evidence = [], []
    for first, second in zip(bands[:-1], bands[1:]):
        if (np.median(second[1]) - np.median(first[2])) / scale[1] < MIN_THICKNESS_MM:
            continue
        upper, lower = _fit_line(first[0], first[2], scale), _fit_line(second[0], second[1], scale)
        region = _between(upper, lower, mask.shape, scale) & inside
        pairs.append((upper, lower, first[3] + second[3]))
        evidence.append(float(p_fascicle[region].mean()) if region.sum() >= 500 else 0.0)
    if not pairs:
        return None, None, mask, False
    upper, lower, contours = pairs[int(np.argmax(evidence))]
    best = sorted(evidence, reverse=True)
    ambiguous = len(pairs) > 1 and best[0] > 0 and best[1] >= AMBIGUITY * best[0]
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_WIDTH] > MIN_OBSTACLE_WIDTH * mask.shape[1]:
            x, y = centres[i] / scale
            ambiguous |= upper[0] * x + upper[1] + 2.0 < y < lower[0] * x + lower[1] - 2.0
    chosen = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(chosen, [c.reshape(-1, 1, 2) for c in contours], -1, 1, cv2.FILLED)
    return upper, lower, chosen, bool(ambiguous)


# ---------------------------------------------------------------------------------------------- measurement "lines"
def _thickness(upper, lower):
    left, right = max(upper[2], lower[2]), min(upper[3], lower[3])
    if right - left < 3:
        left, right = min(upper[2], lower[2]), max(upper[3], lower[3])
    x = left + np.array((0.1, 0.5, 0.9)) * (right - left)
    return float(np.mean((lower[0] * x + lower[1]) - (upper[0] * x + upper[1])))


def _find_lines(p, upper, lower, scale):
    """Elongated bright spots in the muscle -> rows (PA, FL, visible length, x of the upper and of the lower end)."""
    region = _between(upper, lower, p.shape, scale)
    if region.sum() >= 500:  # brighter than the neighbourhood (2 mm) by one standard deviation
        sigma = dict(sigmaX=2 * scale[0], sigmaY=2 * scale[1])
        mean = cv2.GaussianBlur(p, (0, 0), **sigma)
        sd = np.sqrt(np.maximum(cv2.GaussianBlur(p * p, (0, 0), **sigma) - mean * mean, 0))
        mask = (p > mean + sd) & (p > 0.005) & region
    else:
        mask = p > 0.01
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rows = []
    for contour in contours:
        if len(contour) <= MIN_CONTOUR_POINTS:
            continue
        points = contour[:, 0, :] / np.array(scale)
        centre = points.mean(0)
        _, spread, axes = np.linalg.svd(points - centre, full_matrices=False)
        if spread[0] < MIN_ELONGATION * (spread[1] + 1e-9):
            continue
        if not upper[0] * centre[0] + upper[1] < centre[1] < lower[0] * centre[0] + lower[1]:
            continue
        x, y = points.T
        inside = (y > upper[0] * x + upper[1] + INSIDE_MARGIN_MM) & (y < lower[0] * x + lower[1] - INSIDE_MARGIN_MM)
        if inside.mean() < MIN_INSIDE:
            continue
        d = axes[0]
        denominator = [d[1] - line[0] * d[0] for line in (upper, lower)]
        if min(np.abs(denominator)) < 1e-9:
            continue
        ends = [centre + (line[0] * centre[0] + line[1] - centre[1]) / q * d for line, q in zip((upper, lower), denominator)]
        along = np.array([1.0, lower[0]]) / np.hypot(1, lower[0])
        pa = np.degrees(np.arccos(np.clip(abs(d @ along), 0, 1)))
        rows.append((pa, np.linalg.norm(ends[0] - ends[1]), np.ptp((points - centre) @ d), ends[0][0], ends[1][0]))
    return np.array(rows).reshape(-1, 5)


def _weighted_median(v, w):
    order = np.argsort(v)
    c = np.cumsum(w[order])
    return float(v[order][np.searchsorted(c, c[-1] / 2)])


def _length_is_noisy(angles, pa):
    """FL is about MT / sin(PA). True if the standard error of PA changes it by more than ``MAX_LENGTH_NOISE``."""
    error = np.radians(1.4826 * np.median(np.abs(angles - np.median(angles))) / np.sqrt(len(angles)))
    return error / np.tan(np.radians(max(pa, 1.0))) > MAX_LENGTH_NOISE


def _plausible_thickness(mt, height_mm):
    return 5 <= mt <= 0.9 * height_mm


def measure_lines(p_fascicle, muscle, scale):
    upper, lower, _, ambiguous = muscle
    if upper is None:
        return None
    height_mm, width_mm = p_fascicle.shape[0] / scale[1], p_fascicle.shape[1] / scale[0]
    mt = _thickness(upper, lower)
    gaps = [(lower[0] * x + lower[1]) - (upper[0] * x + upper[1]) for x in (0.0, width_mm)]
    crossing_or_steep = gaps[0] * gaps[1] < 0 or abs(np.degrees(np.arctan(lower[0]))) > 20
    if ambiguous or crossing_or_steep or not _plausible_thickness(mt, height_mm):
        return None
    f = _find_lines(p_fascicle, upper, lower, scale)
    f = f[(f[:, 0] >= 5) & (f[:, 0] <= 45) & (f[:, 1] >= 30) & (f[:, 1] <= 200)]
    if len(f) > 2:  # outliers of PA
        distance = np.abs(f[:, 0] - np.median(f[:, 0]))
        f = f[distance <= 3.0 * max(np.median(distance), 1.0)]
    if len(f) < 2:
        return None
    pa = _weighted_median(f[:, 0], f[:, 2])
    far_outside = ((f[:, 3:] < -width_mm) | (f[:, 3:] > 2 * width_mm)).any(1).mean() > 0.5
    if far_outside or _length_is_noisy(f[:, 0], pa):
        return None
    return pa, _weighted_median(f[:, 1], f[:, 2]), mt


# ---------------------------------------------------------------------------------------------- measurement "geometry"
def measure_geometry(p_fascicle, muscle, scale):
    upper, lower, bands, ambiguous = muscle
    if ambiguous:
        return None
    mask = p_fascicle > 0.01
    if upper is not None:
        region = _between(upper, lower, p_fascicle.shape, scale)
        if region.sum() >= 500:
            mask = (p_fascicle >= np.quantile(p_fascicle[region], 1 - FASCICLE_AREA)) & (p_fascicle > 0) & region
        mask = mask & _between(upper, lower, p_fascicle.shape, scale, INSIDE_MARGIN_MM)
    m = measure_maps(bands.astype(np.float32), mask.astype(np.float32), 1 / scale[0], 1 / scale[1])
    f = m["fascicles"]
    if m["aponeuroses"] is None or len(f) < 2 or not _plausible_thickness(m["mt"], p_fascicle.shape[0] / scale[1]):
        return None
    return None if _length_is_noisy(f[:, 1], m["pa"]) else (m["pa"], m["fl"], m["mt"])


# ---------------------------------------------------------------------------------------------- one image
def predict_maps(networks, path):
    """Probability maps of all networks and the (height, width) of the image."""
    return {name: predict_map(network, path) for name, network in networks.items()}, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).shape


def measure_image_maps(maps, shape, px_per_cm, aspect, roi):
    """{column: [PA, FL, MT]} for both fascicle networks and both measurements; a failed measurement is NaN."""
    scale = np.array([aspect * px_per_cm / 10, px_per_cm / 10])
    full = {name: cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) for name, p in maps.items()}
    out = {}
    for name in DL_TRACK_FASCICLE:
        muscle = find_muscle(full["aponeurosis"], full[name], scale, roi)
        for kind, function in (("lines", measure_lines), ("geometry", measure_geometry)):
            values = None if muscle is None else function(full[name], muscle, scale)
            out[f"dl_track_{name}_{kind}"] = [np.nan] * 3 if values is None else [float(v) for v in values]
    return out
