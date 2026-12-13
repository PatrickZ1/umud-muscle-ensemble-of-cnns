"""Dense fascicle direction from a few labelled fascicles.

A fascicle label gives the direction only on thin lines. The networks need it in every pixel, so the labelled directions are extended
to the whole image by diffusion. Directions are handled as doubled-angle vectors (u, v) = (cos 2a, sin 2a), because a fascicle has no
start and end: the angles a and a + 180 degrees are the same direction and give the same vector.

The diffusion solves div(D grad u) = 0 and div(D grad v) = 0 with the labelled pixels as fixed values. The tensor
D = I + ALPHA t t' is (1 + ALPHA) times stronger along the local direction t than across it, so a label spreads mainly along its
fascicle. D depends on the solution, so the equations are solved repeatedly, first on a coarse and then on finer grids.

A second equation with the same D, div(D grad c) = DECAY c with c = 1 on the labels, gives a confidence c that decreases with the
distance to the labels. It is converted to the concentration kappa of a von Mises distribution of the doubled angle, which the
training uses as the weight of the direction.
"""

import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import zoom
from cupyx.scipy.sparse import coo_matrix
from cupyx.scipy.sparse.linalg import LinearOperator, cg
from scipy.ndimage import distance_transform_edt

ALPHA, DECAY = 7.0, 0.0005
# grid size, number of solutions, mean squared change at which to stop, relative tolerance of the linear solver
LEVELS = [(64, 1, None, 1e-2), (256, 5, 1e-3, 1e-2), (512, 10, 1e-4, 3e-4)]
# kappa = 1 / (KAPPA_SIGMA^2 + (1 - c) / (KAPPA_SLOPE c)). Both constants were fitted on 500 masks: one fascicle was left out, and the
# likelihood of its directions under the field of the other fascicles was maximised.
KAPPA_SIGMA, KAPPA_SLOPE = 1 / 15.6503, 93.4804


def kappa_from_confidence(c):
    c = np.clip(c, 0.0, 1.0)
    return 1.0 / (KAPPA_SIGMA ** 2 + 1.0 / KAPPA_SLOPE * (1.0 - c + 1e-8) / (c + 1e-8) + 1e-8)


def _solve(matrix, right_side, start, tolerance):
    """Conjugate gradients with the diagonal as preconditioner."""
    diagonal = matrix.diagonal()
    diagonal[diagonal == 0] = 1.0
    inverse = 1.0 / diagonal
    solution, _ = cg(matrix, right_side, x0=start, M=LinearOperator(matrix.shape, matvec=lambda x: inverse * x), rtol=tolerance)
    if cp.isnan(solution).any():
        raise ValueError("the diffusion equation has no finite solution")
    return solution


def _diffuse(known, u_known, v_known, start, decay, steps, stop, tolerance):
    """Solution on one grid. ``known``: labelled pixels, ``start``: u, v and confidence to begin with."""
    n = known.size
    known = cp.asarray(known)
    free = ~known.ravel()
    n_free = int(free.sum())
    number = cp.full(n, -1, dtype=cp.int32)  # pixel -> row of the linear system
    number[free] = cp.arange(n_free, dtype=cp.int32)
    boundary_u, boundary_v = (cp.where(known, cp.asarray(a), 0.0).ravel() for a in (u_known, v_known))
    u, v, confidence = (cp.asarray(a, dtype=cp.float64) for a in start)

    # every pixel is connected to its eight neighbours
    index = cp.arange(n).reshape(known.shape)
    pairs = [(index[:, :-1], index[:, 1:]), (index[:-1], index[1:]), (index[:-1, :-1], index[1:, 1:]), (index[:-1, 1:], index[1:, :-1])]
    rows = [i.ravel() for a, b in pairs for i in (a, b)]
    columns = [i.ravel() for a, b in pairs for i in (b, a)]
    all_rows = cp.concatenate(rows + [cp.arange(n)])
    all_columns = cp.concatenate(columns + [cp.arange(n)])
    inner = free[all_rows] & free[all_columns]

    def solve(values, boundary, x0):
        """Values in the free pixels; the known pixels are moved to the right side."""
        full = coo_matrix((values, (all_rows, all_columns)), shape=(n, n)).tocsr()
        system = coo_matrix((values[inner], (number[all_rows[inner]], number[all_columns[inner]])), shape=(n_free, n_free)).tocsr()
        x = boundary.copy()
        x[free] = _solve(system, -full.dot(boundary)[free], x0.ravel()[free], tolerance)
        return x.reshape(known.shape)

    for step in range(steps):
        dxx, dyy, dxy = 1.0 + ALPHA * (1 + u) / 2.0, 1.0 + ALPHA * (1 - u) / 2.0, ALPHA * v / 2.0
        weights = [0.5 * (dxx[:, :-1] + dxx[:, 1:]), 0.5 * (dyy[:-1] + dyy[1:]),
                   0.25 * (dxy[:-1, :-1] + dxy[1:, 1:]), -0.25 * (dxy[:-1, 1:] + dxy[1:, :-1])]
        weights = [w.ravel() for w in weights for _ in range(2)]
        diagonal = cp.zeros(n, dtype=cp.float64)
        for i, w in zip(rows, weights):  # one block after the other: a single sum would depend on the order of the GPU threads
            diagonal[i] += w
        off_diagonal = cp.concatenate([-w for w in weights])
        values = cp.concatenate([off_diagonal, diagonal])
        new_u, new_v = solve(values, boundary_u, u), solve(values, boundary_v, v)
        length = cp.sqrt(new_u ** 2 + new_v ** 2)
        length[length == 0] = 1.0
        new_u, new_v = new_u / length, new_v / length
        change = float(cp.mean((new_u - u) ** 2 + (new_v - v) ** 2))
        u, v = new_u, new_v
        if stop is not None and change < stop and step > 0:
            break
    # with the matrix of the last step
    confidence = solve(cp.concatenate([off_diagonal, diagonal + decay]), known.ravel().astype(cp.float64), confidence)
    return u, v, confidence


def direction_field(points, vectors):
    """Labelled points (N, 2; x, y in px) with doubled-angle vectors (N, 2) -> u, v, kappa in every pixel."""
    full_size, start = LEVELS[-1][0], None
    for size, steps, stop, tolerance in LEVELS:
        x, y = np.clip(np.round(points * (size / full_size)).astype(int), 0, size - 1).T
        known = np.zeros((size, size), dtype=bool)
        u_known, v_known = np.zeros((size, size)), np.zeros((size, size))
        known[y, x], u_known[y, x], v_known[y, x] = True, vectors[:, 0], vectors[:, 1]
        if start is None:  # each pixel starts with the direction of the nearest label
            nearest = tuple(distance_transform_edt(~known, return_distances=False, return_indices=True))
            start = u_known[nearest], v_known[nearest], known
        else:
            start = [zoom(a, size / a.shape[0], order=1) for a in start]
        # on a coarse grid, the steps are longer, so the confidence has to decay faster per pixel
        start = _diffuse(known, u_known, v_known, start, DECAY * full_size / size, steps, stop, tolerance)
    u, v, confidence = (a.get() for a in start)
    return u, v, kappa_from_confidence(confidence)
