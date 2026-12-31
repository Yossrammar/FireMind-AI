"""A tiny world that shows one patch of every paintable terrain, for the pictures of the editor."""

import numpy as np

from firemind.world.environment import PRESETS, Environment
from firemind.world.generator import create_props
from firemind.world.map_config import MapConfig
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import House, Path, WorldMap

SAMPLES = (Terrain.DENSE_FOREST, Terrain.SPARSE_FOREST, Terrain.BUSH, Terrain.GRASS, Terrain.WATER, Terrain.ROCK,
           Terrain.BUILDING, Terrain.FIREBREAK)
COLS, PATCH_ROWS = 7, 4  # size of one patch; the patches lie below each other


def patch_centre(terrain: Terrain) -> tuple[float, float]:
    return COLS / 2, (SAMPLES.index(terrain) + 0.5) * PATCH_ROWS


def create_sample(environment: Environment) -> WorldMap:
    grid = np.repeat(np.array(SAMPLES), PATCH_ROWS)[:, None].repeat(COLS, axis=1)
    x, y = patch_centre(Terrain.BUILDING)
    house = House(col=int(x - 1.5), row=int(y - 1), cols=3, rows=2, style=1)
    grid[grid == Terrain.BUILDING] = Terrain.GRASS
    grid[grid == Terrain.WATER] = Terrain.GRASS
    middle = int(patch_centre(Terrain.WATER)[1])
    grid[middle - 1:middle + 1] = Terrain.WATER  # the cells below the river
    grid[house.row:house.row + house.rows, house.col:house.col + house.cols] = Terrain.BUILDING

    across = np.linspace(-1, COLS + 1, 60)
    river = Path(np.column_stack((across, np.full(60, patch_centre(Terrain.WATER)[1]))), np.full(60, 0.95))
    trees, bushes, rocks, conifer_chance = create_props(
        grid, PRESETS[environment].growth, np.random.default_rng(335))  # chosen for a good mix of trees
    return WorldMap(seed=5, config=MapConfig(environment=environment), name="Sample", terrain=grid,
                    vegetation=np.zeros(grid.shape), trees=trees, bushes=bushes, rocks=rocks, houses=(house,),
                    villages=((x, y),), rivers=(river,), roads=(), bridges=(),
                    plantable=np.isin(grid, FOREST_TYPES), tree_count=np.zeros(grid.shape, dtype=int),
                    conifer_chance=conifer_chance)
