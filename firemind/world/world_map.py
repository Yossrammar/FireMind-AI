"""Data model of a generated map.

The logical grid (`terrain`, `tree_count`) is what future simulation phases use.
The other fields describe the same world with continuous coordinates, measured
in cells, so the renderer can draw smooth shapes instead of squares.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from firemind.world.map_config import MapConfig
from firemind.world.terrain import Terrain

Bridge = tuple[tuple[float, float], tuple[float, float]]  # both ends of the deck
FAR = -99.0  # signed distance used where no path exists
REACH = 3.0  # cells around a path in which distance_field is exact


class Species(IntEnum):
    OAK = 0
    MAPLE = 1
    BIRCH = 2
    PINE = 3
    SPRUCE = 4


@dataclass(frozen=True, slots=True)
class Prop:
    """A tree, bush or rock. `kind` is the tree species (always 0 for bushes and rocks)."""
    x: float
    y: float
    size: int     # 0 small, 1 medium, 2 large
    variant: int  # which graphical variation to use
    kind: int = 0


@dataclass(frozen=True, slots=True)
class House:
    """A house covering cols x rows whole cells, starting at (col, row)."""
    col: int
    row: int
    cols: int
    rows: int
    style: int

    @property
    def door(self) -> tuple[float, float]:
        return self.col + self.cols / 2, self.row + self.rows


@dataclass(frozen=True)
class Path:
    """A curve through the map: N points (x, y) and the half width at each point."""
    points: np.ndarray
    half_width: np.ndarray

    def signed_distance(self, x, y) -> np.ndarray:
        """Distance to the edge of the path: positive inside, negative outside.

        The path is treated as a chain of closely spaced discs. Every row of the
        table belongs to one disc and every column to one queried position.
        """
        x, y = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)
        px, py = self.points.astype(np.float32).T[:, :, None]
        inside = self.half_width[:, None] - np.hypot(x.ravel() - px, y.ravel() - py)
        return inside.max(axis=0).reshape(x.shape)


def union_distance(paths: tuple[Path, ...], x, y) -> np.ndarray:
    """Signed distance to the nearest of several paths; FAR when there are none."""
    result = np.full(np.shape(x), FAR, dtype=np.float32)
    for path in paths:
        np.maximum(result, path.signed_distance(x, y), out=result)
    return result


def distance_field(paths: tuple[Path, ...], cols: int, rows: int, samples: int) -> np.ndarray:
    """Like union_distance, but for a whole map with `samples` values per cell and side.

    Each disc only updates its neighbourhood, which is much faster than comparing
    every sample with every path point. Values beyond REACH cells are not exact.
    """
    field = np.full((rows * samples, cols * samples), -REACH, dtype=np.float32)
    y, x = (np.mgrid[0:rows * samples, 0:cols * samples].astype(np.float32) + 0.5) / samples
    for path in paths:
        for (px, py), half in zip(path.points.tolist(), path.half_width.tolist()):
            top, bottom = (min(max(int((py + d) * samples), 0), field.shape[0]) for d in (-REACH - half, REACH + half))
            left, right = (min(max(int((px + d) * samples), 0), field.shape[1]) for d in (-REACH - half, REACH + half))
            if top < bottom and left < right:
                window = np.s_[top:bottom, left:right]
                np.maximum(field[window], half - np.hypot(x[window] - px, y[window] - py), out=field[window])
    return field


@dataclass(frozen=True)
class WorldMap:
    seed: int
    config: MapConfig        # seed + config recreate the map exactly
    name: str
    terrain: np.ndarray      # [row, col] -> Terrain value
    vegetation: np.ndarray   # [row, col] -> 0..1 growth potential that shaped the forest
    trees: tuple[Prop, ...]
    bushes: tuple[Prop, ...]
    rocks: tuple[Prop, ...]
    houses: tuple[House, ...]
    villages: tuple[tuple[float, float], ...]  # village centres
    rivers: tuple[Path, ...]
    roads: tuple[Path, ...]
    bridges: tuple[Bridge, ...]
    plantable: np.ndarray    # [row, col] -> True where a tree could stand (see map_config)
    tree_count: np.ndarray   # [row, col] -> number of trees standing in the cell

    @property
    def rows(self) -> int:
        return self.terrain.shape[0]

    @property
    def cols(self) -> int:
        return self.terrain.shape[1]

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.cols and 0 <= row < self.rows

    def terrain_at(self, col: int, row: int) -> Terrain:
        # Explicit check: numpy would silently accept negative indices.
        if not self.in_bounds(col, row):
            raise IndexError(f"cell ({col}, {row}) is outside the map")
        return Terrain(int(self.terrain[row, col]))
