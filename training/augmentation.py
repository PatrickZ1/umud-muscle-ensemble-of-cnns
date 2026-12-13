"""Random changes of the training images.

``draw_parameters`` draws all random numbers of one sample on the CPU. ``augment`` applies them to a whole batch on the GPU. All geometric
changes are combined into one map from the pixels of the new image to positions in the original image, so each image is interpolated
only once. The targets follow the same map: the fascicle directions are rotated with its derivative, and the edges of the aponeuroses
are found again as the positions where the map crosses the old edge.
"""

import math

import numpy as np
import skimage.draw
import torch
import torch.nn.functional as F

SIZE = 512

# probability of each change
FLIP, SQUEEZE, ROTATE, CROP_OR_PAD, ELASTIC = 0.5, 0.3, 0.3, 0.5, 0.6
NOISE, DOWNSAMPLE, INTENSITY_CURVE, CONTRAST, OBJECTS, BLUR = 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
CROP = 0.75  # share of crops among CROP_OR_PAD

MAX_SQUEEZE = 3.0  # one axis shrinks by up to this factor
MAX_ROTATION = 10.0  # deg
MAX_PAD = 40  # px
MAX_OBJECTS, MAX_OBJECT_SIZE = 5, 100  # px
MAX_BLUR = 5.0  # px, standard deviation
ELASTIC_GRIDS = {4: 15.0, 6: 5.0, 8: 5.0}  # number of control points per axis: standard deviation of their displacement (px)
MIN_DETERMINANT = 0.1  # the elastic deformation must not fold the image or compress it more than this
MAX_DAMPING = 0.2  # see ``elastic_displacement``
NOISE_KINDS = ("gaussian", "speckle", "poisson")
CURVES = ("gamma", "sigmoid", "exponential", "logarithmic", "asymmetric sigmoid")


# ------------------------------------------------------------------------------------------------ random parameters
def _affine_map(rng):
    """Flip, squeeze, rotation, and crop or padding, applied to the image in this order, as one map:
    position in the original = matrix @ position in the new image + shift."""
    matrix, shift = np.eye(2), np.zeros(2)
    centre = np.full(2, (SIZE - 1) / 2)

    def add(m, s):
        nonlocal matrix, shift
        matrix, shift = matrix @ m, matrix @ s + shift

    if rng.random() < FLIP:
        add(np.diag([-1.0, 1.0]), np.array([SIZE - 1.0, 0.0]))
    if rng.random() < SQUEEZE:
        s = np.exp(rng.uniform(np.log(1 / MAX_SQUEEZE), 0))
        m = np.diag([1 / s, 1.0] if rng.random() < 0.5 else [1.0, 1 / s])
        add(m, centre - m @ centre)
    if rng.random() < ROTATE:
        a = np.deg2rad(rng.uniform(-MAX_ROTATION, MAX_ROTATION))
        m = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        add(m, centre - m @ centre)
    if rng.random() < CROP_OR_PAD:
        if rng.random() < CROP:  # at least half the width and height; the upper border moves by up to a third, so the muscle stays visible
            width, height = rng.integers(SIZE // 2, SIZE), rng.integers(SIZE // 2, SIZE)
            left, top = rng.integers(0, SIZE - width), rng.integers(0, SIZE // 3)
            sx, sy = width / SIZE, min(height, SIZE - top) / SIZE
            add(np.diag([sx, sy]), np.array([left - 0.5 + 0.5 * sx, top - 0.5 + 0.5 * sy]))
        else:  # black borders left and right or above and below
            left, right, top, bottom = rng.integers(0, MAX_PAD, size=4)
            if rng.random() < 0.5:
                left = right = 0
            else:
                top = bottom = 0
            sx, sy = SIZE / (SIZE - left - right), SIZE / (SIZE - top - bottom)
            add(np.diag([sx, sy]), np.array([(0.5 - left) * sx - 0.5, (0.5 - top) * sy - 0.5]))
    return matrix, shift


def _draw_object(image, rng):
    value = rng.uniform(-1, 1)
    kind = rng.choice(["ellipse", "rectangle", "line"])
    if kind == "ellipse":
        y, x = skimage.draw.ellipse(rng.integers(0, SIZE), rng.integers(0, SIZE), rng.integers(5, MAX_OBJECT_SIZE), rng.integers(5, MAX_OBJECT_SIZE),
                                    rotation=rng.uniform(-np.pi, np.pi), shape=image.shape)
    elif kind == "rectangle":
        width, height = rng.integers(5, MAX_OBJECT_SIZE), rng.integers(5, MAX_OBJECT_SIZE)
        y, x = skimage.draw.rectangle(start=(rng.integers(0, SIZE - height), rng.integers(0, SIZE - width)), extent=(height, width), shape=image.shape)
    else:
        y, x = skimage.draw.line(*rng.integers(0, SIZE, size=4))
    image[y, x] = value


def draw_parameters(rng):
    """Random numbers for one sample. All arrays have the same shape in every sample, so that they can be stacked to a batch."""
    matrix, shift = _affine_map(rng)
    p = {"matrix": matrix.astype(np.float32), "shift": shift.astype(np.float32), "elastic": np.float32(rng.random() < ELASTIC)}
    for n, std in ELASTIC_GRIDS.items():
        grid = rng.normal(0, std, size=(2, n, n))
        grid -= grid.mean(axis=(1, 2), keepdims=True)
        grid[:, [0, -1], :] = grid[:, :, [0, -1]] = 0  # the image borders stay in place
        p[f"elastic_grid_{n}"] = grid.astype(np.float32)

    noise, before = rng.random() < NOISE, rng.random() < 0.5
    p["noise_before"], p["noise_after"] = np.bool_(noise and before), np.bool_(noise and not before)  # before or after the other changes
    p["noise_kind"] = np.int64(rng.integers(len(NOISE_KINDS)))
    p["noise_std"] = np.float32(np.exp(rng.uniform(np.log(0.01), np.log(1))))
    p["poisson_scale"] = np.float32(2 ** np.ceil(rng.uniform(0, 9)))
    p["noise_seed"] = np.int64(rng.integers(0, 2 ** 62))

    p["downsample"] = np.bool_(rng.random() < DOWNSAMPLE)
    p["downsample_factor"] = np.float32(np.exp(rng.uniform(np.log(1 / 4), 0)))
    p["upsample_nearest"] = np.bool_(rng.random() < 0.5)

    p["curve"] = np.bool_(rng.random() < INTENSITY_CURVE)
    kind = int(rng.integers(len(CURVES)))
    a, c = 1.0, 1.0
    if CURVES[kind] == "gamma":
        a = np.exp(rng.uniform(np.log(0.25), np.log(4)))
    elif "sigmoid" in CURVES[kind]:
        a, c = np.exp(rng.uniform(-1, 1)), np.exp(rng.uniform(-1, 1))
    else:
        a = np.exp(rng.uniform(-5, 5))
    p["curve_kind"], p["curve_a"], p["curve_c"] = np.int64(kind), np.float32(a), np.float32(c)

    p["contrast"] = np.bool_(rng.random() < CONTRAST)
    p["contrast_range"] = np.array([rng.uniform(0, 0.25), rng.uniform(0.75, 1)], np.float32)

    objects = np.full((SIZE, SIZE), np.nan, np.float32)  # NaN = no object
    if rng.random() < OBJECTS:
        for _ in range(rng.integers(1, MAX_OBJECTS + 1)):
            _draw_object(objects, rng)
    p["objects"] = objects.astype(np.float16)

    p["blur"] = np.bool_(rng.random() < BLUR)
    p["blur_sigma"] = rng.uniform(0, MAX_BLUR, size=2).astype(np.float32)  # vertical, horizontal
    return {f"augment_{name}": value for name, value in p.items()}


def vertical_scale(parameters):
    """Original px per px of the new image along a column, for the conversion to mm."""
    return float(np.linalg.norm(parameters["augment_matrix"][:, 1]))


# ------------------------------------------------------------------------------------------------ geometry
def elastic_displacement(p):
    """Smooth random displacement (B, 2, H, W) in px and its derivative (B, 2, 2, H, W).

    The displacements of three control grids are added, from coarse to fine. If adding the next grid would compress the image too much,
    that is, if the determinant of the map falls below MIN_DETERMINANT, its amplitude is reduced by bisection. The sum of the coarser grids is
    then reduced slightly as well, which leaves more room for the finer one."""
    active = p["elastic"]
    b, device = len(active), active.device
    total, total_derivative = torch.zeros(b, 2, SIZE, SIZE, device=device), torch.zeros(b, 2, 2, SIZE, SIZE, device=device)
    if not bool((active > 0).any()):
        return total, total_derivative

    def expand(a, dims):
        return a.view(-1, *[1] * dims)

    for n in ELASTIC_GRIDS:
        new = F.interpolate(p[f"elastic_grid_{n}"] * expand(active, 3), size=(SIZE, SIZE), mode="bicubic", align_corners=True)
        derivative = torch.stack([torch.gradient(new, dim=3)[0], torch.gradient(new, dim=2)[0]], dim=2)

        def smallest_determinant(amplitude):
            damping = 1.0 - MAX_DAMPING * (1.0 - amplitude)
            d = expand(damping, 4) * total_derivative + expand(amplitude, 4) * derivative
            return ((1 + d[:, 0, 0]) * (1 + d[:, 1, 1]) - d[:, 0, 1] * d[:, 1, 0]).flatten(1).amin(1)

        amplitude = torch.ones(b, device=device)
        fine = smallest_determinant(amplitude) >= MIN_DETERMINANT
        if not bool(fine.all()):
            low, high = torch.zeros(b, device=device), torch.ones(b, device=device)
            for _ in range(15):
                middle = (low + high) / 2
                good = smallest_determinant(middle) >= MIN_DETERMINANT
                low, high = torch.where(good, middle, low), torch.where(good, high, middle)
            amplitude = torch.where(fine, amplitude, low)
        damping = 1.0 - MAX_DAMPING * (1.0 - amplitude)
        total = expand(damping, 3) * total + expand(amplitude, 3) * new
        total_derivative = expand(damping, 4) * total_derivative + expand(amplitude, 4) * derivative
    return total, total_derivative


def turn_directions(direction, derivative):
    """Doubled-angle vectors at the original positions -> vectors in the new image. ``derivative``: of the map from new to original."""
    angle = 0.5 * torch.atan2(direction[:, 1], direction[:, 0])
    x, y = torch.cos(angle), torch.sin(angle)
    new_x = derivative[:, 1, 1] * x - derivative[:, 0, 1] * y  # inverse of the derivative, up to a factor
    new_y = -derivative[:, 1, 0] * x + derivative[:, 0, 0] * y
    length = torch.sqrt(new_x ** 2 + new_y ** 2).clamp(min=1e-8)
    new_x, new_y = new_x / length, new_y / length
    return torch.stack([new_x ** 2 - new_y ** 2, 2 * new_x * new_y], dim=1)


def move_edges(edges, known, source_x, source_y, valid):
    """Edges (B, 2, W) of the original image -> edges of the new image and where they are known. In every column of the new image, the edge is the first
    position, from the top, at which the original position passes from above the old edge to below it."""
    b, height, width = source_x.shape
    last = edges.shape[-1] - 1
    inside = (source_x >= 0) & (source_x <= last)
    left = source_x.floor().clamp(0, last - 1)
    fraction = (source_x - left).clamp(0, 1)
    left = left.long().flatten(1)
    new_edges, new_known = torch.zeros(b, 2, width, device=edges.device), torch.zeros(b, 2, width, dtype=torch.bool, device=edges.device)
    for k in range(2):
        def at(values, index):
            return values[:, k].gather(1, index).view(b, height, width)

        usable = inside & at(known, left) & at(known, left + 1)
        below = source_y - (at(edges, left) * (1 - fraction) + at(edges, left + 1) * fraction)  # distance below the old edge
        crossing = (below[:, :-1] < 0) & (below[:, 1:] >= 0) & usable[:, :-1] & usable[:, 1:]
        row = crossing.to(torch.uint8).argmax(1, keepdim=True)
        before, after = below.gather(1, row)[:, 0], below.gather(1, row + 1)[:, 0]
        position = row[:, 0] + before / (before - after).clamp(max=-1e-12)
        pixel = position.round().long().clamp(0, height - 1)
        new_known[:, k] = crossing.any(1) & valid.gather(1, pixel[:, None])[:, 0]
        new_edges[:, k] = torch.where(new_known[:, k], position, torch.zeros_like(position))
    return new_edges, new_known


def _change_geometry(batch, p):
    device = batch["image"].device
    displacement, derivative = elastic_displacement(p)
    y, x = torch.meshgrid(torch.arange(SIZE, device=device, dtype=torch.float32), torch.arange(SIZE, device=device, dtype=torch.float32), indexing="ij")
    x, y = x + displacement[:, 0], y + displacement[:, 1]
    m, s = p["matrix"], p["shift"]
    source_x = m[:, 0, 0, None, None] * x + m[:, 0, 1, None, None] * y + s[:, 0, None, None]
    source_y = m[:, 1, 0, None, None] * x + m[:, 1, 1, None, None] * y + s[:, 1, None, None]
    grid = torch.stack([2 * source_x / (SIZE - 1) - 1, 2 * source_y / (SIZE - 1) - 1], dim=-1)

    def sample(a, mode="bilinear"):
        return F.grid_sample(a, grid, mode=mode, padding_mode="zeros", align_corners=True)

    valid = sample(batch["valid"].float()[:, None], "nearest")[:, 0] > 0.5
    batch["image"] = sample(batch["image"] + 1) - 1
    batch["valid"] = valid
    if "direction" in batch:
        derivative = torch.einsum("bik,bkjhw->bijhw", m, torch.eye(2, device=device).view(1, 2, 2, 1, 1) + derivative)
        batch["direction"] = turn_directions(sample(batch["direction"]), derivative) * valid[:, None]
        batch["kappa"] = sample(batch["kappa"][:, None])[:, 0].clamp(min=0) * valid
        batch["edges"], batch["edges_known"] = move_edges(batch["edges"], batch["edges_known"], source_x, source_y, valid)
    else:
        batch["masks"] = sample(batch["masks"]) * valid[:, None]
        batch["aponeurosis_weight"] = sample(batch["aponeurosis_weight"]) * valid[:, None]
        batch["fascicle_class"] = (sample(batch["fascicle_class"].float()[:, None], "nearest")[:, 0] * valid).to(torch.uint8)


# ------------------------------------------------------------------------------------------------ grey values
def _add_noise(x, kind, std, poisson_scale, generator):
    """``x``: image in [-1, 1]"""
    if kind == "gaussian":
        return x + torch.randn(x.shape, generator=generator, device=x.device) * std
    x = ((x + 1) / 2).clamp(0, 1)
    if kind == "speckle":
        x = x + x * torch.randn(x.shape, generator=generator, device=x.device) * std
    else:
        x = torch.poisson(x * poisson_scale, generator=generator) / poisson_scale
    return x * 2 - 1


def _apply_curve(x, kind, a, c):
    """Monotone curve of the grey values."""
    x = ((x + 1) / 2).clamp(0, 1)
    if kind == "gamma":
        x = x ** a
    elif "sigmoid" in kind:
        x = x ** a / (x ** a + (c if kind.startswith("asymmetric") else 1) * (1 - x) ** a).clamp(min=1e-12)
    elif abs(a - 1) >= 1e-3:
        x = (a ** x - 1) / (a - 1) if kind == "exponential" else torch.log1p((a - 1) * x) / math.log(a)
    return x * 2 - 1


def _blur(x, sigma, vertical):
    if sigma < 1e-3:
        return x
    radius = int(4.0 * sigma + 0.5)
    kernel = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    kernel = kernel / kernel.sum()
    kernel = kernel / kernel.sum()  # again, as in our runs: this only affects the rounding
    padding = (0, 0, radius, radius) if vertical else (radius, radius, 0, 0)
    return F.conv2d(F.pad(x, padding, mode="reflect"), kernel.view((1, 1, -1, 1) if vertical else (1, 1, 1, -1)))


def _change_grey_values(batch, p):
    images = []
    for i in range(len(batch["image"])):
        x = batch["image"][i:i + 1]
        generator = torch.Generator(device=x.device).manual_seed(int(p["noise_seed"][i]))
        noise = NOISE_KINDS[int(p["noise_kind"][i])], float(p["noise_std"][i]), float(p["poisson_scale"][i]), generator
        if p["noise_before"][i]:
            x = _add_noise(x, *noise)
        if p["downsample"][i]:
            n = max(1, int(round(SIZE * float(p["downsample_factor"][i]))))
            x = F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False)
            x = (F.interpolate(x, size=(SIZE, SIZE), mode="nearest") if p["upsample_nearest"][i]
                 else F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False))
        if p["curve"][i]:
            x = _apply_curve(x, CURVES[int(p["curve_kind"][i])], float(p["curve_a"][i]), float(p["curve_c"][i]))
        if p["contrast"][i]:
            low, high = (float(v) for v in p["contrast_range"][i])
            x = ((x + 1) / 2 * (high - low) + low) * 2 - 1
        x = torch.where(batch["valid"][i:i + 1, None], x, torch.full_like(x, -1.0))
        objects = p["objects"][i:i + 1, None].float()
        covered = torch.isfinite(objects)
        x = torch.where(covered, objects, x)
        if "masks" in batch:  # the structures below an object are not visible, so the segmentation networks are not trained there
            batch["aponeurosis_weight"][i] = batch["aponeurosis_weight"][i] * ~covered[0, 0]
            batch["fascicle_class"][i] = batch["fascicle_class"][i] * ~covered[0, 0]
        if p["noise_after"][i]:
            x = _add_noise(x, *noise)
        if p["blur"][i]:
            vertical, horizontal = (float(v) for v in p["blur_sigma"][i])
            x = _blur(_blur(x, vertical, True), horizontal, False)
        images.append(x.clamp(-1, 1))
    batch["image"] = torch.cat(images)


@torch.no_grad()
def augment(batch):
    """Apply the parameters of ``draw_parameters`` to a batch of ``TrainingData`` on the GPU."""
    p = {name.removeprefix("augment_"): batch.pop(name) for name in list(batch) if name.startswith("augment_")}
    _change_geometry(batch, p)
    _change_grey_values(batch, p)
    return batch
