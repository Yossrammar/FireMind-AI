"""Data model of a generated map.

The logical grid (`terrain`, `tree_count`) is what the simulation and the statistics use.
The other fields describe the same world with continuous coordinates, measured
in cells, so the renderer can draw smooth shapes instead of squares.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import IntEnum

import numpy as np

from firemind.world.map_config import MapConfig
from firemind.world.terrain import FOREST_TYPES, Terrain

Bridge = tuple[tuple[float, float], tuple[float, float]]  # both ends of the deck
FAR = -99.0  # signed distance used where no path exists
TREE_RADIUS = (0.40, 0.50, 0.61)  # canopy radius in cells for sizes 0, 1, 2
BUSH_RADIUS = (0.17, 0.22, 0.28)
ROCK_RADIUS = (0.20, 0.28, 0.37)
Cell = tuple[int, int]  # col, row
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

    def cells(self, margin: int = 0) -> list[Cell]:
        """All cells (col, row) of the house, or also those up to `margin` cells around it."""
        return [(col, row) for row in range(self.row - margin, self.row + self.rows + margin)
                for col in range(self.col - margin, self.col + self.cols + margin)]

    @property
    def door(self) -> tuple[float, float]:
        return self.col + self.cols / 2, self.row + self.rows


Content = tuple[Terrain, tuple[Prop, ...]]  # terrain of a cell and the trees, bushes or rocks in it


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
    conifer_chance: np.ndarray  # [row, col] -> 0..1, share of pines and spruces among new trees
    # What stood where firebreaks are now. With this a firebreak can be removed again.
    cleared: Mapping[Cell, Content] = field(default_factory=dict)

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


def props_by_cell(world: WorldMap) -> dict[Cell, tuple[Prop, ...]]:
    """Trees, bushes and rocks sorted by the cell (col, row) they stand in. Only read the result: a map never
    changes, so it is sorted once and then remembered."""
    if "_props_by_cell" not in vars(world):
        vars(world)["_props_by_cell"] = _sort_props(world)
    return vars(world)["_props_by_cell"]


def _sort_props(world: WorldMap) -> dict[Cell, tuple[Prop, ...]]:
    found: dict[Cell, list[Prop]] = {}
    for plant in world.trees + world.bushes + world.rocks:
        found.setdefault((int(plant.x), int(plant.y)), []).append(plant)
    return {cell: tuple(plants) for cell, plants in found.items()}


def with_contents(world: WorldMap, contents: Mapping[Cell, Content], **changes) -> WorldMap:
    """Copy of a map in which some cells have another content. `changes` replaces further fields.

    Everything that stands outside these cells is taken over as it is.
    """
    terrain, tree_count = world.terrain.copy(), world.tree_count.copy()
    added: dict[str, list[Prop]] = {"trees": [], "bushes": [], "rocks": []}
    before = props_by_cell(world)
    removed = {id(prop) for cell in contents for prop in before.get(cell, ())}
    for (col, row), (kind, props) in contents.items():
        terrain[row, col] = kind
        tree_count[row, col] = len(props) if kind in FOREST_TYPES else 0
        if props:
            added["trees" if kind in FOREST_TYPES else "bushes" if kind == Terrain.BUSH else "rocks"] += props
    for name, new in added.items():
        old: Iterable[Prop] = getattr(world, name)
        kept = [prop for prop in old if id(prop) not in removed]
        if new or len(kept) != len(old):
            changes[name] = tuple(kept + new)
    result = replace(world, **({"terrain": terrain, "tree_count": tree_count} | changes))
    after = before | {cell: tuple(props) for cell, (_, props) in contents.items()}
    vars(result)["_props_by_cell"] = {cell: props for cell, props in after.items() if props}
    return result
