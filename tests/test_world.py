"""Map generation, deterministic seeds, terrain placement, bounds and statistics."""

import numpy as np
import pytest

from firemind.config import MAP_COLS, MAP_ROWS
from firemind.world.generator import generate_world
from firemind.world.network import create_network
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import TERRAIN_INFO, Terrain


def connected_groups(mask: np.ndarray) -> int:
    """Number of separate groups of cells that touch by their sides."""
    remaining = {tuple(cell) for cell in np.argwhere(mask)}
    groups = 0
    while remaining:
        groups += 1
        stack = [remaining.pop()]
        while stack:
            r, c = stack.pop()
            for cell in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if cell in remaining:
                    remaining.remove(cell)
                    stack.append(cell)
    return groups


def touches_opposite_edges(mask: np.ndarray) -> bool:
    return bool((mask[0].any() and mask[-1].any()) or (mask[:, 0].any() and mask[:, -1].any()))


# --- Generation ---------------------------------------------------------------

def test_map_has_expected_size_and_all_terrain_types(world):
    assert (world.cols, world.rows) == (MAP_COLS, MAP_ROWS) == (60, 40)
    assert set(np.unique(world.terrain)) == {int(t) for t in Terrain if t != Terrain.FIREBREAK}  # only made by hand
    assert set(TERRAIN_INFO) == set(Terrain)


def test_forest_share_is_sensible(world):
    stats = compute_statistics(world)
    assert 0.35 < stats.forest_cover < 0.70
    assert len(world.houses) >= 6


# --- Seeds ----------------------------------------------------------------------

def test_same_seed_gives_identical_world(one_world):
    again = generate_world(one_world.seed)
    assert np.array_equal(one_world.terrain, again.terrain)
    assert np.array_equal(one_world.vegetation, again.vegetation)
    assert np.array_equal(one_world.rivers[0].points, again.rivers[0].points)
    assert (one_world.trees, one_world.bushes, one_world.rocks) == (again.trees, again.bushes, again.rocks)
    assert (one_world.houses, one_world.name, one_world.bridges) == (again.houses, again.name, again.bridges)


def test_different_seeds_give_different_worlds():
    assert not np.array_equal(generate_world(1).terrain, generate_world(2).terrain)


# --- Placement ------------------------------------------------------------------

def test_river_and_road_cross_the_whole_map(world):
    water = np.isin(world.terrain, (Terrain.WATER, Terrain.BRIDGE))
    road = np.isin(world.terrain, (Terrain.ROAD, Terrain.BRIDGE))
    assert connected_groups(water) == 1 and touches_opposite_edges(water)
    assert connected_groups(road) == 1 and touches_opposite_edges(road)


@pytest.mark.parametrize("seed", range(300))
def test_road_enters_the_water_exactly_once(seed):
    network = create_network(MAP_COLS, MAP_ROWS, 1, 1, np.random.default_rng(seed))
    (river,), (road,) = network.rivers, network.roads
    x, y = road.points.T
    inside = (x >= 0) & (x < MAP_COLS) & (y >= 0) & (y < MAP_ROWS)
    over_water = river.signed_distance(x, y) > 0
    assert np.count_nonzero(np.diff(over_water.astype(int)) == 1) == 1
    assert inside[over_water].all()


def test_houses_do_not_overlap_and_match_the_grid(world):
    covered = np.zeros(world.terrain.shape, dtype=int)
    for house in world.houses:
        assert world.in_bounds(house.col, house.row)
        assert world.in_bounds(house.col + house.cols - 1, house.row + house.rows - 1)
        covered[house.row:house.row + house.rows, house.col:house.col + house.cols] += 1
    assert covered.max() == 1
    assert np.array_equal(covered == 1, world.terrain == Terrain.BUILDING)


@pytest.mark.parametrize("props, allowed", [
    ("trees", {Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST}),
    ("bushes", {Terrain.BUSH}),
    ("rocks", {Terrain.ROCK}),
])
def test_props_stand_on_matching_terrain(world, props, allowed):
    assert {world.terrain_at(int(p.x), int(p.y)) for p in getattr(world, props)} == allowed


def test_tree_density_matches_terrain(world):
    dense = world.tree_count[world.terrain == Terrain.DENSE_FOREST]
    sparse = world.tree_count[world.terrain == Terrain.SPARSE_FOREST]
    assert dense.min() >= 3 and dense.max() <= 4
    assert sparse.min() >= 1 and sparse.max() <= 2


# --- Bounds -----------------------------------------------------------------------

def test_corner_cells_are_inside(one_world):
    for cell in ((0, 0), (59, 0), (0, 39), (59, 39)):
        assert one_world.in_bounds(*cell)
        assert isinstance(one_world.terrain_at(*cell), Terrain)


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (60, 0), (0, 40), (39, 59)])
def test_cells_outside_the_map_are_rejected(one_world, cell):
    assert not one_world.in_bounds(*cell)
    with pytest.raises(IndexError):
        one_world.terrain_at(*cell)


# --- Statistics -----------------------------------------------------------------------

def test_statistics_match_the_map(world):
    stats = compute_statistics(world)
    assert sum(stats.cells.values()) == stats.total_cells == 60 * 40
    for terrain in Terrain:
        assert stats.cells[terrain] == np.count_nonzero(world.terrain == terrain)
    assert stats.trees == len(world.trees) == world.tree_count.sum()
    assert stats.buildings == len(world.houses)
    assert stats.road_cells == stats.cells[Terrain.ROAD] + stats.cells[Terrain.BRIDGE]


def test_statistics_follow_changes_in_the_data():
    world = generate_world(5)
    before = compute_statistics(world)
    row, col = np.argwhere(world.terrain == Terrain.DENSE_FOREST)[0]
    removed = int(world.tree_count[row, col])
    world.terrain[row, col] = Terrain.GRASS
    world.tree_count[row, col] = 0
    after = compute_statistics(world)
    assert after.trees == before.trees - removed
    assert after.forest_cells == before.forest_cells - 1
