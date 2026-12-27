"""Map statistics, always computed from the actual map data."""

from dataclasses import dataclass

import numpy as np

from firemind.world.terrain import FOREST_TYPES, ROAD_TYPES, Terrain
from firemind.world.world_map import WorldMap


@dataclass(frozen=True)
class MapStatistics:
    total_cells: int
    cells: dict[Terrain, int]  # number of cells of each terrain type
    trees: int
    buildings: int             # houses, not building cells

    @property
    def forest_cells(self) -> int:
        return sum(self.cells[t] for t in FOREST_TYPES)

    @property
    def road_cells(self) -> int:
        return sum(self.cells[t] for t in ROAD_TYPES)

    @property
    def forest_cover(self) -> float:
        return self.forest_cells / self.total_cells


def compute_statistics(world: WorldMap) -> MapStatistics:
    counts = np.bincount(world.terrain.ravel(), minlength=len(Terrain))
    return MapStatistics(
        total_cells=world.terrain.size,
        cells={t: int(counts[t]) for t in Terrain},
        trees=int(world.tree_count.sum()),
        buildings=len(world.houses),
    )
