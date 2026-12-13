"""Test-time augmentation: 17 variants of each image, and the maps that bring the predictions back to the original image.

Geometric variants (flip, shrinking in x or y, small rotations) move the image content. Their predictions have to be moved
back: positions by the inverse map and fascicle directions by the linear part of the map. The distributions over the rows of
a column are moved back through their cumulative sums, because interpolating a sharp distribution directly would blur it.
Intensity variants (noise, gamma, contrast, drawn objects) need no inverse.

A geometric map is written as ``source = M @ target + t`` in pixel coordinates (x, y), i.e. the value at ``target`` in the
transformed image is read at ``source`` in the original.
"""

import numpy as np
import skimage.draw
import torch
import torch.nn.functional as F

from settings import IMAGE_SIZE as SIZE

ROTATION_DEG = 4.0
SHRINK = 0.85
GAUSSIAN_NOISE, SPECKLE_NOISE = 0.03, 0.05
GAMMAS = (0.8, 1.25)
CONTRAST_RANGE = (0.08, 0.92)
MAX_OBJECTS, MAX_OBJECT_SIZE = 3, 40


# ---------------------------------------------------------------------------------------------- geometric variants
def _flip():
    return np.diag([-1.0, 1.0]), np.array([SIZE - 1.0, 0.0])


def _about_centre(m):
    centre = np.full(2, (SIZE - 1) / 2)
    return m, centre - m @ centre


def _shrink(x=1.0, y=1.0):
    return _about_centre(np.diag([1 / x, 1 / y]))


def _rotation(degrees):
    a = np.deg2rad(degrees)
    return _about_centre(np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]))


def _compose(maps):
    """One map for several, applied to the image in the given order."""
    m, t = np.eye(2), np.zeros(2)
    for m2, t2 in maps:
        m, t = m @ m2, m @ t2 + t
    return m, t


def _pixel_grid(height, width, first_row=0.0):
    rows, cols = torch.meshgrid(torch.arange(height, dtype=torch.float64) + first_row, torch.arange(width, dtype=torch.float64), indexing="ij")
    return cols, rows


def _sample(x, grid, padding):
    return F.grid_sample(x[None], grid[None], mode="bilinear", padding_mode=padding, align_corners=True)[0]


class Geometric:
    def __init__(self, name, *maps):
        self.name = name
        self.m, self.t = _compose(maps)
        m_inverse = np.linalg.inv(self.m)

        def to_target(x, y):
            dx, dy = x - self.t[0], y - self.t[1]
            return m_inverse[0, 0] * dx + m_inverse[0, 1] * dy, m_inverse[1, 0] * dx + m_inverse[1, 1] * dy

        def normalised(x, y):
            return torch.stack([2 * x / (SIZE - 1) - 1, 2 * y / (SIZE - 1) - 1], dim=-1)

        x, y = _pixel_grid(SIZE, SIZE)
        self.forward_grid = normalised(self.m[0, 0] * x + self.m[0, 1] * y + self.t[0], self.m[1, 0] * x + self.m[1, 1] * y + self.t[1])
        tx, ty = to_target(x, y)
        self.inverse_grid = normalised(tx, ty)
        self.inside = (tx >= 0) & (tx <= SIZE - 1) & (ty >= 0) & (ty <= SIZE - 1)
        # the same for the boundaries between the rows (y = -0.5, 0.5, ...), where the cumulative sums are defined
        tx, ty = to_target(*_pixel_grid(SIZE + 1, SIZE, first_row=-0.5))
        self.boundary_grid = torch.stack([2 * tx / (SIZE - 1) - 1, 2 * (ty + 0.5) / SIZE - 1], dim=-1)

    def forward(self, image, valid, seed):
        shifted = torch.from_numpy(image.astype(np.float64) + 1)[None]  # pixels from outside the image become -1 (black)
        return (_sample(shifted, self.forward_grid, "zeros")[0] - 1).numpy().astype(np.float32)

    def inverse_maps(self, x):
        """Maps (C, H, W) without direction -> (maps, weight (H, W)): weight 0 where the variant does not show the pixel."""
        out = _sample(torch.from_numpy(x.astype(np.float64)), self.inverse_grid, "border")
        return out.numpy().astype(np.float32), self.inside.numpy().astype(np.float32)

    def inverse_orientation(self, uv):
        """Doubled-angle vectors (2, H, W) -> (vectors, weight (H, W)). The position and the direction are moved back."""
        s = _sample(torch.from_numpy(uv.astype(np.float64)), self.inverse_grid, "zeros")
        length = torch.sqrt((s**2).sum(0))
        angle = 0.5 * torch.atan2(s[1], s[0])
        x, y = torch.cos(angle), torch.sin(angle)
        x, y = self.m[0, 0] * x + self.m[0, 1] * y, self.m[1, 0] * x + self.m[1, 1] * y
        norm = torch.sqrt(x**2 + y**2).clamp(min=1e-12)
        x, y = x / norm, y / norm
        out = torch.stack([length * (x**2 - y**2), length * 2 * x * y])
        return out.numpy().astype(np.float32), self.inside.numpy().astype(np.float32)

    def inverse_rows(self, p, valid):
        """Row distributions (2, H, W) of the image columns -> (distributions, weight (W,)).

        A column has weight 0 if the variant does not show all of its valid pixels, since the edge could be in the missing part.
        """
        cumulative = torch.cat([torch.zeros(2, 1, SIZE, dtype=torch.float64), torch.from_numpy(p.astype(np.float64)).cumsum(1)], dim=1)
        boundaries = _sample(cumulative, self.boundary_grid, "border")
        out = (boundaries[:, 1:] - boundaries[:, :-1]).clamp(min=0)
        mass = out.sum(1, keepdim=True)
        out = torch.where(mass > 1e-6, out / mass.clamp(min=1e-6), torch.full_like(out, 1.0 / SIZE))
        v = torch.from_numpy(valid)
        complete = (self.inside | ~v).all(0) & v.any(0) & (mass[:, 0] > 0.5).all(0)
        return out.numpy().astype(np.float32), complete.numpy().astype(np.float32)


# ---------------------------------------------------------------------------------------------- intensity variants
def _gaussian_noise(x, valid, rng):
    return x + rng.normal(0, GAUSSIAN_NOISE, x.shape)


def _speckle_noise(x, valid, rng):
    x01 = np.clip((x + 1) / 2, 0, 1)
    return (x01 + x01 * rng.normal(0, SPECKLE_NOISE, x.shape)) * 2 - 1


def _gamma(exponent):
    return lambda x, valid, rng: np.where(valid, np.clip((x + 1) / 2, 0, 1) ** exponent * 2 - 1, -1.0)


def _low_contrast(x, valid, rng):
    low, high = CONTRAST_RANGE
    return np.where(valid, ((x + 1) / 2 * (high - low) + low) * 2 - 1, -1.0)


def draw_random_object(image, rng, max_size):
    """Draw one ellipse, rectangle or line of constant grey value into the image (``training/augmentation.py`` has its own version)."""
    grey = rng.uniform(-1, 1)
    kind = rng.choice(["ellipse", "rectangle", "line"])
    if kind == "ellipse":
        centre_and_radii = rng.integers(0, SIZE), rng.integers(0, SIZE), rng.integers(5, max_size), rng.integers(5, max_size)
        y, x = skimage.draw.ellipse(*centre_and_radii, rotation=rng.uniform(-np.pi, np.pi), shape=image.shape)
    elif kind == "rectangle":
        width, height = rng.integers(5, max_size), rng.integers(5, max_size)
        start = rng.integers(0, SIZE - height), rng.integers(0, SIZE - width)
        y, x = skimage.draw.rectangle(start=start, extent=(height, width), shape=image.shape)
    else:
        y, x = skimage.draw.line(*rng.integers(0, SIZE, size=4))
    image[y, x] = grey


def _objects(x, valid, rng):
    x = x.copy()
    for _ in range(rng.integers(1, MAX_OBJECTS + 1)):
        draw_random_object(x, rng, MAX_OBJECT_SIZE)
    return x


class Intensity:
    def __init__(self, name, function, stream):
        self.name, self.function, self.stream = name, function, stream

    def forward(self, image, valid, seed):
        """``seed`` depends only on the image, so repeated runs draw the same noise and objects."""
        rng = np.random.default_rng([seed, self.stream])
        return np.clip(self.function(image, valid, rng), -1, 1).astype(np.float32)

    def inverse_maps(self, x):
        return x, None

    def inverse_orientation(self, uv):
        return uv, None

    def inverse_rows(self, p, valid):
        return p, None


def variants():
    """The original image, 9 geometric and 7 intensity variants."""
    geometric = {"shrink_x": _shrink(x=SHRINK), "shrink_y": _shrink(y=SHRINK),
                 "rotate_plus": _rotation(ROTATION_DEG), "rotate_minus": _rotation(-ROTATION_DEG)}
    return [
        Intensity("original", lambda x, valid, rng: x, 0),
        Geometric("flip", _flip()),
        *[Geometric(name, m) for name, m in geometric.items()],
        *[Geometric(f"flip_{name}", _flip(), m) for name, m in geometric.items()],
        Intensity("gaussian_noise", _gaussian_noise, 1),
        Intensity("speckle_noise", _speckle_noise, 2),
        Intensity("gamma_low", _gamma(GAMMAS[0]), 3),
        Intensity("gamma_high", _gamma(GAMMAS[1]), 4),
        Intensity("low_contrast", _low_contrast, 5),
        Intensity("objects_1", _objects, 6),
        Intensity("objects_2", _objects, 7),
    ]
