"""Every map setting must influence the generated map, including the extreme values."""

from dataclasses import replace

import numpy as np
import pytest

from firemind.world.generator import generate_world
from firemind.world.map_config import LIMITS, MAX_SEED, InvalidConfiguration, MapConfig, MapSize, random_config
from firemind.world.network import _draw_network, create_network, is_coherent
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import Terrain

FOREST = (Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST)
ROADS = (Terrain.ROAD, Terrain.BRIDGE)
LOWEST = {field: low for field, (low, _) in LIMITS.items()}
HIGHEST = {field: high for field, (_, high) in LIMITS.items()} | {"rock_density": 10}  # 90 % + 10 % = 100 %


def check_world(world) -> None:
    """Rules that every map must respect, whatever its settings."""
    config, terrain = world.config, world.terrain
    assert terrain.shape == (config.size.rows, config.size.cols)
    assert len(world.rivers) == config.rivers
    assert len(world.roads) == config.roads
    assert len(world.villages) == config.villages
    assert len(world.houses) >= 3 * config.villages

    # Houses: inside the map, separate, and exactly on the building cells, so never on water or roads.
    covered = np.zeros(terrain.shape, dtype=int)
    for house in world.houses:
        assert world.in_bounds(house.col, house.row)
        assert world.in_bounds(house.col + house.cols - 1, house.row + house.rows - 1)
        covered[house.row:house.row + house.rows, house.col:house.col + house.cols] += 1
    assert covered.max(initial=0) <= 1
    assert np.array_equal(covered == 1, terrain == Terrain.BUILDING)

    # Densities are exact shares of the plantable land.
    land = np.count_nonzero(world.plantable)
    forest = np.count_nonzero(np.isin(terrain, FOREST))
    assert abs(forest - land * config.forest_density / 100) <= 1
    assert abs(np.count_nonzero(terrain == Terrain.DENSE_FOREST) - forest * config.dense_share / 100) <= 1
    assert abs(np.count_nonzero(terrain == Terrain.ROCK) - land * config.rock_density / 100) <= 1
    bushes = np.count_nonzero(terrain == Terrain.BUSH)
    assert config.bush_density > 0 or bushes == 0
    assert world.plantable[np.isin(terrain, FOREST + (Terrain.ROCK,))].all()

    # Statistics are counted from the same data.
    stats = compute_statistics(world)
    assert sum(stats.cells.values()) == stats.total_cells == terrain.size
    assert stats.trees == len(world.trees) == world.tree_count.sum()
    assert stats.forest_cells == forest and stats.buildings == len(world.houses)
    assert stats.road_cells == np.count_nonzero(np.isin(terrain, ROADS))


# --- Sizes and extreme values ------------------------------------------------------

@pytest.mark.parametrize("size, shape", [(MapSize.SMALL, (30, 40)), (MapSize.MEDIUM, (40, 60)), (MapSize.LARGE, (60, 90))])
def test_map_sizes(size, shape):
    world = generate_world(11, MapConfig(size=size))
    assert world.terrain.shape == shape
    check_world(world)


@pytest.mark.parametrize("size", MapSize)
@pytest.mark.parametrize("values", [LOWEST, HIGHEST], ids=["lowest", "highest"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_all_settings_at_their_limits(size, values, seed):
    check_world(generate_world(seed, MapConfig(size=size, **values)))


@pytest.mark.parametrize("field", LIMITS)
def test_each_setting_changes_the_map(field):
    low, high = LIMITS[field]
    base = MapConfig(forest_density=60)  # leaves room for the highest rock density
    maps = [generate_world(8, replace(base, **{field: value})) for value in (low, high)]
    for world in maps:
        check_world(world)
    assert np.mean(maps[0].terrain != maps[1].terrain) > 0.05


@pytest.mark.parametrize("seed", range(25))
def test_random_configurations_are_valid(seed):
    config = random_config()
    assert config.problems() == []
    check_world(generate_world(seed, config))


# --- Infrastructure ------------------------------------------------------------------

def test_map_without_any_infrastructure():
    world = generate_world(4, MapConfig(villages=0, rivers=0, roads=0))
    check_world(world)
    assert not np.isin(world.terrain, (Terrain.WATER, *ROADS, Terrain.BUILDING)).any()
    assert world.bridges == ()


@pytest.mark.parametrize("missing", ["villages", "rivers", "roads"])
def test_each_infrastructure_type_can_be_absent(missing):
    world = generate_world(6, replace(MapConfig(villages=2, rivers=2, roads=2), **{missing: 0}))
    check_world(world)
    absent = {"villages": Terrain.BUILDING, "rivers": Terrain.WATER, "roads": Terrain.ROAD}[missing]
    assert not (world.terrain == absent).any()
    if missing != "villages":
        assert world.bridges == () and not (world.terrain == Terrain.BRIDGE).any()


@pytest.mark.parametrize("size", MapSize)
@pytest.mark.parametrize("rivers", range(4))
@pytest.mark.parametrize("roads", range(5))
def test_rivers_and_roads_form_a_coherent_network(size, rivers, roads):
    for seed in range(6):
        network = create_network(size.cols, size.rows, rivers, roads, np.random.default_rng(seed))
        assert (len(network.rivers), len(network.roads)) == (rivers, roads)
        assert is_coherent(network, size.cols, size.rows)


@pytest.mark.parametrize("size", MapSize)
def test_straight_fallback_is_always_coherent(size):
    """The last attempt (bend = 0) must succeed, otherwise the generator could return a bad network."""
    for rivers in range(4):
        for roads in range(5):
            for vertical in (True, False):
                network = _draw_network(size.cols, size.rows, vertical, rivers, roads, 0.0, np.random.default_rng(1))
                assert is_coherent(network, size.cols, size.rows)


def test_one_bridge_for_every_crossing():
    world = generate_world(5, MapConfig(size=MapSize.LARGE, rivers=3, roads=4))
    assert len(world.bridges) == 3 * 2  # two of the four roads cross the rivers, two run beside them
    for (ax, ay), (bx, by) in world.bridges:
        assert world.terrain_at(int((ax + bx) / 2), int((ay + by) / 2)) == Terrain.BRIDGE


def test_villages_are_separate():
    world = generate_world(5, MapConfig(size=MapSize.LARGE, villages=3))
    centres = np.array(world.villages)
    for i in range(3):
        for j in range(i):
            assert np.hypot(*(centres[i] - centres[j])) > 10


# --- Determinism -----------------------------------------------------------------------

def test_same_seed_and_settings_give_the_same_map():
    config = MapConfig(size=MapSize.SMALL, forest_density=45, villages=2, rivers=2, roads=3)
    first, second = generate_world(99, config), generate_world(99, config)
    assert np.array_equal(first.terrain, second.terrain)
    assert (first.trees, first.bushes, first.rocks, first.houses, first.bridges, first.name) == \
        (second.trees, second.bushes, second.rocks, second.houses, second.bridges, second.name)


def test_scenario_name():
    automatic = generate_world(3).name
    assert automatic
    named = generate_world(3, MapConfig(name="Black Forest"))
    assert named.name == "Black Forest"
    assert np.array_equal(named.terrain, generate_world(3).terrain)  # a name never changes the terrain
    assert generate_world(3, MapConfig(name="   ")).name == automatic


# --- Invalid settings --------------------------------------------------------------------

@pytest.mark.parametrize("changes, expected", [
    ({"forest_density": 9}, "Forest density"), ({"forest_density": 91}, "Forest density"),
    ({"dense_share": 101}, "Dense forest share"), ({"rock_density": -1}, "Rock density"),
    ({"bush_density": 81}, "Bush density"), ({"villages": 4}, "Villages"), ({"rivers": -1}, "Rivers"),
    ({"roads": 5}, "Roads"), ({"roads": 1.5}, "Roads"), ({"size": "huge"}, "Map size"),
    ({"name": "x" * 29}, "name"), ({"forest_density": 90, "rock_density": 11}, "more than 100%"),
])
def test_invalid_settings_are_explained(changes, expected):
    config = replace(MapConfig(), **changes)
    assert len(config.problems()) == 1 and expected in config.problems()[0]
    with pytest.raises(InvalidConfiguration, match=expected):
        generate_world(1, config)


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, 1.5, "7"])
def test_invalid_seed_is_rejected(seed):
    with pytest.raises(InvalidConfiguration, match="seed"):
        generate_world(seed)
