"""Smooth random fields used by map generation and ground painting."""

from functools import lru_cache

import numpy as np


def smoothstep(low: float, high: float, x):
    """Ease x from 0 (at low) to 1 (at high). Works with low > high (falling ramp)."""
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bspline_weights(positions: np.ndarray, count: int) -> np.ndarray:
    """Matrix of cubic B-spline weights that blends `count` control values at `positions`.

    Each position is influenced by its 4 nearest control values, which is why
    the result is smooth and shows no trace of the underlying grid.
    """
    base = np.floor(positions).astype(int)
    f = positions - base
    parts = (
        (1 - f) ** 3 / 6,
        (3 * f**3 - 6 * f**2 + 4) / 6,
        (-3 * f**3 + 3 * f**2 + 3 * f + 1) / 6,
        f**3 / 6,
    )
    weights = np.zeros((len(positions), count), dtype=np.float32)
    rows = np.arange(len(positions))
    for offset, part in enumerate(parts, start=-1):
        weights[rows, np.clip(base + offset, 0, count - 1)] += part
    return weights


def upsample(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """Smoothly enlarge a cell grid; value [r, c] is located at the centre of cell (c, r)."""
    return upsample_part(grid, height, width, np.s_[0:height, 0:width])


def upsample_part(grid: np.ndarray, height: int, width: int, part: tuple[slice, slice]) -> np.ndarray:
    """The same, but only the given rows and columns of the enlarged grid are calculated."""
    weights, near = [], []
    for count, size, wanted in zip(grid.shape, (height, width), part):
        # Only the values up to 2 cells around the part have an influence.
        first, last = int(wanted.start * count / size) - 2, int(wanted.stop * count / size) + 3
        near.append(slice(max(0, first), min(count, last)))
        weights.append(upsample_weights(count, size)[wanted, near[-1]])
    return weights[0] @ grid[tuple(near)].astype(np.float32) @ weights[1].T


@lru_cache(maxsize=128)
def upsample_weights(count: int, size: int) -> np.ndarray:
    """Weights that enlarge `count` cells to `size` samples along one axis."""
    return _bspline_weights((np.arange(size) + 0.5) * count / size - 0.5, count)


def fractal_noise(height: int, width: int, feature: float, octaves: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Noise in 0..1. `feature` is the size (in output samples) of the largest blobs.

    Every octave adds details twice as small and half as strong.
    """
    return NoiseField(height, width, feature, octaves, rng).values


@lru_cache(maxsize=256)
def _lattice_weights(start: int, stop: int, feature: float, count: int, whole: bool) -> tuple[np.ndarray, slice]:
    """Weights for the samples start..stop of one axis, and the part of the `count` lattice values they refer to."""
    positions = np.arange(start, stop) / feature + 1
    first, last = (0, count) if whole else (int(positions[0]) - 1, min(count, int(positions[-1]) + 3))
    return _bspline_weights(positions - first, last - first), slice(first, last)


class NoiseField:
    """Fractal noise of which any part can be calculated again later.

    Only the small random lattices have to be remembered for that, not the large result:
    set `values` to None when the whole field is not needed any more.
    """

    def __init__(self, height: int, width: int, feature: float, octaves: int, rng: np.random.Generator):
        self.shape = height, width
        self._octaves = []  # (random lattice, size of its cells in output samples, strength)
        strength = 1.0
        for _ in range(octaves):
            lattice = rng.random((int(height / feature) + 4, int(width / feature) + 4), dtype=np.float32)
            self._octaves.append((lattice, feature, strength))
            strength *= 0.5
            feature = max(feature / 2, 1.0)
        total = self._sum(np.s_[0:height, 0:width])
        self._low, self._high = float(total.min()), float(total.max())
        self.values: np.ndarray | None = self._scaled(total)

    def part(self, part: tuple[slice, slice]) -> np.ndarray:
        """The noise of the given rows and columns."""
        return self.values[part] if self.values is not None else self._scaled(self._sum(part))

    def _scaled(self, total: np.ndarray) -> np.ndarray:
        return (total - self._low) / (self._high - self._low)

    def _sum(self, part: tuple[slice, slice]) -> np.ndarray:
        total = np.zeros([wanted.stop - wanted.start for wanted in part], dtype=np.float32)
        for lattice, feature, strength in self._octaves:
            (rows, near_rows), (cols, near_cols) = (
                _lattice_weights(wanted.start, wanted.stop, feature, count, wanted.stop - wanted.start == size)
                for wanted, count, size in zip(part, lattice.shape, self.shape))
            total += strength * (rows @ lattice[near_rows, near_cols] @ cols.T)
        return total
