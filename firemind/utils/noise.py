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
        np.add.at(weights, (rows, np.clip(base + offset, 0, count - 1)), part)
    return weights


def upsample(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """Smoothly enlarge a cell grid; value [r, c] is located at the centre of cell (c, r)."""
    rows, cols = grid.shape
    return upsample_weights(rows, height) @ grid.astype(np.float32) @ upsample_weights(cols, width).T


@lru_cache(maxsize=128)
def upsample_weights(count: int, size: int) -> np.ndarray:
    """Weights that enlarge `count` cells to `size` samples along one axis."""
    return _bspline_weights((np.arange(size) + 0.5) * count / size - 0.5, count)


def fractal_noise(height: int, width: int, feature: float, octaves: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Noise in 0..1. `feature` is the size (in output samples) of the largest blobs.

    Every octave adds details twice as small and half as strong.
    """
    total = np.zeros((height, width), dtype=np.float32)
    strength = 1.0
    for _ in range(octaves):
        rows = int(height / feature) + 4
        cols = int(width / feature) + 4
        lattice = rng.random((rows, cols), dtype=np.float32)
        y = np.arange(height) / feature + 1
        x = np.arange(width) / feature + 1
        total += strength * (_bspline_weights(y, rows) @ lattice @ _bspline_weights(x, cols).T)
        strength *= 0.5
        feature = max(feature / 2, 1.0)
    low, high = float(total.min()), float(total.max())
    return (total - low) / (high - low)
