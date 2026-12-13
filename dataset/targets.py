"""Second step of the build: image and training targets of one sample.

All outputs refer to the region of interest (ROI), scaled to 512 x 512 px with its aspect ratio kept; the rest is black. Direct networks
learn the inner edges of both aponeuroses and the fascicle direction, segmentation networks learn masks of the same structures.

Labels are either masks of the download or lines that we drew. Both are converted to the same targets.
"""

import json

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, signal
from scipy.spatial import cKDTree
from skan import Skeleton
from skimage import morphology

from device_layouts import FAMILY_FOLDS, device_family, find_layout
from orientation_field import direction_field

SIZE = 512
# segmentation targets
CENTRELINE_SIGMA = 1.0  # px, fascicles are drawn as lines with a Gaussian profile
NEAR_FASCICLE = 3.0  # px
EDGE_BAND, EDGE_MARGIN = 0.6, 0.3  # mm, see ``bands_from_edges``
COLUMN_MARGIN = 1.0  # mm, see ``regions_from_mask``


# ------------------------------------------------------------------------------------------------ geometry
def to_roi(x, y, roi):
    """Pixel coordinates of the original image -> coordinates in the 512 x 512 image."""
    x, y = np.asarray(x, dtype=np.float64) - roi[0], np.asarray(y, dtype=np.float64) - roi[1]
    width, height = roi[2] - roi[0], roi[3] - roi[1]
    if width > height:
        return x * SIZE / width, (y - height / 2) * SIZE / width + SIZE / 2
    return (x - width / 2) * SIZE / height + SIZE / 2, y * SIZE / height


def read_mask(path, mirrored=False):
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) > 127
    return mask[:, ::-1] if mirrored else mask


# ------------------------------------------------------------------------------------------------ aponeuroses
def aponeurosis_components(mask):
    """The two uppermost objects of a mask (superficial and deep aponeurosis) as separate masks."""
    mask = morphology.remove_small_objects(mask, max_size=100)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    height = [centre[0] for centre in ndimage.center_of_mass(mask, labels, range(1, n + 1))]
    return [labels == i + 1 for i in np.argsort(height)[:2]]


def edges_from_components(components, roi, image_size):
    """Inner edges: lower border of the superficial and upper border of the deep aponeurosis, one height per column of the ROI, NaN where
    there is no label. The outer 2 % at each end of an aponeurosis are left out because the masks are rounded there."""
    edges = []
    for component, superficial in zip(components, (True, False)):
        height, width = component.shape
        rows, columns = np.arange(height)[:, None], np.arange(width)
        edge = np.where(component, rows, -np.inf).max(0) if superficial else np.where(component, rows, np.inf).min(0)
        labelled = np.flatnonzero(component.any(0))
        centre = (labelled[0] + labelled[-1]) / 2
        inside = (columns < centre + (labelled[-1] - centre) * 0.96) & (columns > centre - (centre - labelled[0]) * 0.96) & np.isfinite(edge)
        x, y = to_roi(columns[inside] * image_size[0] / width, edge[inside] * image_size[1] / height, roi)
        edges.append(np.interp(np.arange(SIZE), x, y, left=np.nan, right=np.nan))
    return edges


def edges_from_lines(lines, roi):
    """The same edges from two drawn lines."""
    edges = []
    for line in sorted((np.array(line) for line in lines), key=lambda line: line[:, 1].mean()):
        x, y = to_roi(line[:, 0], line[:, 1], roi)
        order = np.argsort(x)
        edges.append(np.interp(np.arange(SIZE), x[order], y[order], left=np.nan, right=np.nan))
    return edges


def regions_from_mask(components, roi, image_size, mm_per_px):
    """Segmentation targets and weights (2, 512, 512) of both aponeuroses. The weight is zero in columns without a label."""
    target, weight = np.zeros((2, SIZE, SIZE), np.float32), np.zeros((2, SIZE, SIZE), np.float32)
    columns, margin = np.arange(SIZE), COLUMN_MARGIN / mm_per_px
    for i, component in enumerate(components):
        image = Image.fromarray(component.astype(np.float32)).resize(image_size, Image.Resampling.BILINEAR)
        region = np.asarray(ImageOps.pad(image.crop(roi), (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=0))
        target[i] = np.clip(region, 0, 1)
        labelled = np.flatnonzero(region.max(0) > 0.5)
        if len(labelled):
            weight[i][:, (columns >= labelled[0] - margin) & (columns <= labelled[-1] + margin)] = 1.0
    return target, weight


def bands_from_edges(edges, mm_per_px):
    """The same from drawn lines, which give only the inner edge and not the thickness of an aponeurosis. The first 0.6 mm behind the
    edge belong to the aponeurosis; what lies further behind is unknown (weight 0). On the muscle side everything is background from
    0.3 mm on."""
    y = np.arange(SIZE, dtype=np.float32)[:, None]
    target, weight = np.zeros((2, SIZE, SIZE), np.float32), np.zeros((2, SIZE, SIZE), np.float32)
    for i, edge in enumerate(edges):
        edge = np.asarray(edge, np.float32)[None]
        known = np.isfinite(edge)
        edge = np.where(known, edge, 0)
        depth = edge - y if i == 0 else y - edge  # distance behind the edge, negative on the muscle side
        target[i] = np.clip(depth + 0.5, 0, 1) * (depth <= EDGE_BAND / mm_per_px) * known
        weight[i] = (((depth >= -0.5) & (depth <= EDGE_BAND / mm_per_px)) | (depth <= -EDGE_MARGIN / mm_per_px)) & known
    return target, weight


# ------------------------------------------------------------------------------------------------ fascicles
def fascicles_from_mask(mask, roi, image_size):
    """Centre lines of the fascicles in a mask -> points (N, 2) about 1 px apart in the ROI and their doubled-angle vectors, or None."""
    if not mask.any():
        return None
    skeleton = Skeleton(morphology.skeletonize(mask))
    points, vectors = [], []
    for i in range(skeleton.n_paths):
        path = skeleton.path_coordinates(i)[:, ::-1]
        if len(path) < 5:
            continue
        path = np.column_stack(to_roi(path[:, 0] * image_size[0] / mask.shape[1], path[:, 1] * image_size[1] / mask.shape[0], roi))
        steps = np.sqrt((np.diff(path, axis=0) ** 2).sum(1))
        position = np.insert(steps.cumsum() / steps.sum(), 0, 0)
        even = np.linspace(0, 1, max(int(steps.sum() * 1.1), 2))
        x, y = np.interp(even, position, path[:, 0]), np.interp(even, position, path[:, 1])
        window = min(len(x), 31)  # a line is fitted to the neighbouring points: it gives the smoothed position and the direction
        points.append(np.column_stack([signal.savgol_filter(a, window, 1) for a in (x, y)]))
        dx, dy = (signal.savgol_filter(a, window, 1, deriv=1) for a in (x, y))
        angle = np.arctan2(dy, dx)
        vectors.append(np.column_stack((np.cos(2 * angle), np.sin(2 * angle))))
    return (np.concatenate(points), np.concatenate(vectors)) if points else None


def fascicles_from_lines(lines, roi):
    """The same from straight lines that we drew."""
    points, vectors = [], []
    for (x0, y0), (x1, y1) in lines:
        dx, dy = x1 - x0, y1 - y0
        t = np.linspace(0, 1, int(np.hypot(dx, dy) * 1.1))
        points.append(np.stack(to_roi(x0 + t * dx, y0 + t * dy, roi), -1))
        angle = np.arctan2(dy, dx)
        vectors.append(np.tile([np.cos(2 * angle), np.sin(2 * angle)], (len(t), 1)))
    return np.concatenate(points), np.concatenate(vectors)


def combine_fields(fields):
    """Direction fields of several labels of the same image -> one field. Where they disagree, kappa becomes smaller."""
    u, v, kappa = (np.stack(a) for a in zip(*fields))
    weight = kappa + 1
    u, v = (u * weight).sum(0) / weight.sum(0), (v * weight).sum(0) / weight.sum(0)
    length = np.sqrt(u ** 2 + v ** 2)
    kappa = (kappa ** 2).sum(0) / (kappa.sum(0) + 1e-8) * length
    return tuple(a.astype(np.float32) for a in (u / (length + 1e-8), v / (length + 1e-8), kappa))


def encode_field(u, v, kappa):
    """Compact form for the training data: angle (-90 to 90 degrees) in 65536 steps, kappa in half precision."""
    angle = 0.5 * np.arctan2(v, u)
    return np.round((angle + np.pi / 2) / np.pi * 65535).astype(np.uint16), kappa.astype(np.float16)


def centreline_target(points):
    """Segmentation target of the fascicles (Gaussian profile around the centre lines) and the distance to the next centre line."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    distance, _ = cKDTree(points).query(np.stack([x.ravel(), y.ravel()], -1).astype(np.float64), distance_upper_bound=8.0)
    distance = distance.reshape(SIZE, SIZE).astype(np.float32)
    return np.exp(-0.5 * (distance / CENTRELINE_SIGMA) ** 2) * np.isfinite(distance), distance


def points_on_lines(lines, roi):
    """Points on drawn lines, about 0.5 px apart in the ROI."""
    points = []
    for (x0, y0), (x1, y1) in lines:
        x, y = to_roi([x0, x1], [y0, y1], roi)
        t = np.linspace(0, 1, max(int(np.hypot(x[1] - x[0], y[1] - y[0]) * 2), 2))
        points.append(np.stack([x[0] + t * (x[1] - x[0]), y[0] + t * (y[1] - y[0])], -1))
    return np.concatenate(points)


def fascicle_classes(distance, edges, aponeurosis, valid):
    """How reliable the fascicle target is in each pixel. 1: close to a labelled fascicle. 2: no label here, but not every fascicle is
    labelled, so there may be one. 3: outside the muscle, no fascicles. 0: unknown. Training weights class 2 less than 1 and 3."""
    classes = np.zeros((SIZE, SIZE), np.uint8)
    if distance is not None:
        classes[:] = 2
    y = np.arange(SIZE)[:, None]
    superficial, deep = (np.asarray(e)[None] for e in edges)
    both = np.isfinite(superficial) & np.isfinite(deep)
    with np.errstate(invalid="ignore"):
        classes[both & ~((y > superficial) & (y < deep))] = 3
    classes[aponeurosis] = 3
    if distance is not None:
        classes[distance <= NEAR_FASCICLE] = 1
    classes[~valid] = 0
    return classes


# ------------------------------------------------------------------------------------------------ one sample
def build_sample(name, row, annotation_folder, aponeurosis_annotation, geometry=None):
    """All targets of a sample. ``row``: entry of the table of ``select_samples``. ``aponeurosis_annotation``: name of the annotation whose
    aponeurosis lines replace the mask, or None. ``geometry``: (layout name, family, fold, ROI, px per cm) of an image that is not from the
    download. -> row of info.csv, arrays for the direct networks, arrays for the segmentation networks."""
    image = Image.open(row.image)
    if geometry is None:
        layout, roi, px_per_cm = find_layout(image)
        family = device_family(layout)
        fold = FAMILY_FOLDS[family]
    else:
        layout, family, fold, roi, px_per_cm = geometry
    picture = np.asarray(ImageOps.pad(image.crop(roi).convert("L"), (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=0))
    valid = np.asarray(ImageOps.pad(Image.new("1", image.size, 1).crop(roi), (SIZE, SIZE), method=Image.Resampling.NEAREST, color=0))
    scale = SIZE / max(roi[2] - roi[0], roi[3] - roi[1])
    mm_per_px = 10.0 / (px_per_cm * scale)
    annotations = {n: json.loads((annotation_folder / f"{n}.json").read_text()) for n in row.annotations}

    # aponeuroses: the mask of the download, otherwise our lines
    lines = annotations.get(aponeurosis_annotation or name, {"aponeuroses": []})["aponeuroses"]
    from_lines = aponeurosis_annotation is not None or (row.aponeurosis_mask is None and len(lines) == 2)
    if from_lines:
        edges = edges_from_lines(lines, roi)
        aponeurosis, aponeurosis_weight = bands_from_edges(edges, mm_per_px)
    elif row.aponeurosis_mask is not None:
        components = aponeurosis_components(read_mask(row.aponeurosis_mask))
        edges = edges_from_components(components, roi, image.size)
        aponeurosis, aponeurosis_weight = regions_from_mask(components, roi, image.size, mm_per_px)
    else:
        raise ValueError(f"{name}: no label of the aponeuroses")

    # fascicles: all masks of the download and all lines that we drew
    fascicles = [fascicles_from_mask(read_mask(p, flip), roi, image.size) for p, flip in zip(row.fascicle_masks, row.mirrored_masks)]
    fascicles = [f for f in fascicles if f is not None]
    centrelines = [points for points, _ in fascicles]
    drawn = [line for a in annotations.values() for line in a["fascicles"]]
    if drawn:
        fascicles.append(fascicles_from_lines(drawn, roi))
        centrelines.append(points_on_lines(drawn, roi))

    direct = {"image": picture, "valid": np.packbits(valid, axis=-1), "edges": np.stack(edges).astype(np.float32)}
    fascicle, distance = np.zeros((SIZE, SIZE), np.float32), None
    if fascicles:
        direct["angle"], direct["kappa"] = encode_field(*combine_fields([direction_field(*f) for f in fascicles]))
        fascicle, distance = centreline_target(np.concatenate(centrelines))
    in_aponeurosis = np.zeros_like(valid) if from_lines else aponeurosis.max(0) > 0.5
    to_bytes = lambda a: np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
    segmentation = {"aponeurosis": to_bytes(aponeurosis * valid), "aponeurosis_weight": to_bytes(aponeurosis_weight * valid),
                    "fascicle": to_bytes(fascicle * valid), "fascicle_class": fascicle_classes(distance, edges, in_aponeurosis, valid)}

    info = {"id": name, "layout": layout, "family": family, "fold": fold, "width": image.size[0], "height": image.size[1],
            "roi_left": roi[0], "roi_top": roi[1], "roi_right": roi[2], "roi_bottom": roi[3], "px_per_cm": px_per_cm,
            "mm_per_px": mm_per_px, "has_fascicles": bool(fascicles), "n_fascicle_masks": len(row.fascicle_masks),
            "n_fascicle_lines": len(drawn), "aponeuroses_from_lines": from_lines}
    return info, direct, segmentation
