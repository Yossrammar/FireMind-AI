"""Gives painted cells a natural outline: ponds, painted rivers and firebreaks instead of squares.

Neighbouring cells of the same kind are connected like beads on a string: every cell is a disc, two neighbours form
a bar with round ends, four cells in a square fill the space between them. The result is a signed distance like that
of the generated rivers: positive inside, 0 at the border, negative outside. The ground painter can therefore paint
painted and generated water in the same way.
"""

from itertools import product

import numpy as np

SAMPLES = 4           # per cell and direction
REACH = 2             # a cell influences the distances only this many cells around it
RADIUS = 0.5          # half the width of a single line of cells
OUTSIDE, INSIDE = -1.3, 1.0  # distances are exact between these limits

_WINDOW = 2 * REACH + 1
_CENTRES = [(x, y) for y in range(-REACH, REACH + 1) for x in range(-REACH, REACH + 1)]


def _distance_to_shape(corners: list[tuple[int, int]]) -> np.ndarray:
    """Distance of all samples of the middle cell to a point, a line or a square between some cell centres."""
    y, x = (np.mgrid[0:SAMPLES, 0:SAMPLES].reshape(2, -1) + 0.5) / SAMPLES - 0.5
    (ax, ay), (bx, by) = corners[0], corners[-1]
    if len(corners) == 4:
        return np.hypot(np.maximum(np.maximum(ax - x, x - bx), 0), np.maximum(np.maximum(ay - y, y - by), 0))
    length2 = max((bx - ax) ** 2 + (by - ay) ** 2, 1)
    t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length2, 0, 1)
    return np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay))


def _all_shapes() -> tuple[np.ndarray, np.ndarray]:
    """Which cells of the window belong to every possible shape, and the distances to it."""
    found = []
    for x, y in _CENTRES:
        for corners in ([(x, y)], [(x, y), (x + 1, y)], [(x, y), (x, y + 1)], [(x, y), (x + 1, y + 1)],
                        [(x + 1, y), (x, y + 1)], [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]):
            if all(corner in _CENTRES for corner in corners):
                found.append(corners)
    members = np.array([[centre in corners for centre in _CENTRES] for corners in found], dtype=np.float32)
    return members, np.array([_distance_to_shape(corners) for corners in found], dtype=np.float32)


_MEMBERS, _DISTANCES = _all_shapes()
_CENTRE_DISTANCES = np.array([_distance_to_shape([centre]) for centre in _CENTRES], dtype=np.float32)


def windows(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """[cell, 25]: the surroundings of some cells. Beyond the border of the map everything continues as at the border."""
    padded = np.pad(grid, REACH, mode="edge")
    steps = np.array(list(product(range(_WINDOW), repeat=2)))
    return padded[rows[:, None] + steps[:, 0], cols[:, None] + steps[:, 1]]


def signed_distance(inside: np.ndarray, needed: np.ndarray | None = None) -> np.ndarray:
    """[cell, sample] for windows of cells. With `needed`, a shape only counts if it contains one of these cells."""
    complete = inside @ _MEMBERS.T == _MEMBERS.sum(axis=1)
    if needed is not None:
        complete &= needed @ _MEMBERS.T > 0
    outer = RADIUS - np.where(complete[:, :, None], _DISTANCES, 9).min(axis=1)
    inner = nearest(~inside) - RADIUS  # deep inside: how far away is the land?
    return np.clip(np.where(outer < RADIUS, outer, np.maximum(inner, RADIUS)), OUTSIDE, INSIDE)


def nearest(cells: np.ndarray) -> np.ndarray:
    """[cell, sample]: distance to the centre of the nearest marked cell of the window (9 if there is none)."""
    return np.where(cells[:, :, None], _CENTRE_DISTANCES, 9).min(axis=1)
