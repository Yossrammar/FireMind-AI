"""Firebreaks made by hand and the live statistics. Nothing in this file uses pygame."""

import numpy as np
import pytest

from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.simulation.firebreaks import build_firebreaks, building_problem, remove_firebreaks, removal_problem, without_gaps
from firemind.simulation.live_statistics import RATE_TICKS, live_statistics
from firemind.simulation.weather import WEATHER_PRESETS
from firemind.state import AppState
from firemind.tools import FIREBREAK, RESTORE
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import FOREST_TYPES, VEGETATION, Terrain
from firemind.world.world_map import props_by_cell

GRIDS = "terrain", "vegetation", "plantable", "tree_count"


def cells_of(world, *terrains) -> list[tuple[int, int]]:
    return [(int(col), int(row)) for row, col in np.argwhere(np.isin(world.terrain, terrains))]


def data(world) -> tuple:
    return tuple(getattr(world, name).tobytes() for name in GRIDS) + (world.trees, world.bushes, world.rocks, world.houses)


def advance(simulation, ticks):
    for _ in range(ticks):
        simulation.step()


# --- Building and removing ------------------------------------------------------------------------

def test_a_firebreak_replaces_vegetation_by_bare_earth(world):
    simulation, before = FireSimulation.for_world(world), data(world)
    cells = [cell for terrain in VEGETATION for cell in cells_of(world, terrain)[:12]]
    new, changed = build_firebreaks(world, simulation, cells + cells)  # every cell only once
    assert set(changed) == set(cells) and all(content == (Terrain.FIREBREAK, ()) for content in changed.values())
    props = props_by_cell(new)
    for col, row in cells:
        assert new.terrain_at(col, row) == Terrain.FIREBREAK and new.tree_count[row, col] == 0 and (col, row) not in props
        assert simulation.fuel[row, col] == 0 and simulation.state_at(col, row) == FireState.CLEARED
        assert not simulation.combustible[row, col] and not simulation.ignite(col, row)
    assert compute_statistics(new).cells[Terrain.FIREBREAK] == len(cells) == live_statistics(new, simulation).firebreak_cells
    assert len(new.trees) == new.tree_count.sum() and data(world) == before  # the old map is not touched
    simulation.reset()
    assert all(simulation.state_at(*cell) == FireState.CLEARED for cell in cells)  # Reset Fire keeps them

    restored, changed = remove_firebreaks(new, simulation, cells)
    assert set(changed) == set(cells) and not restored.cleared
    assert all(np.array_equal(getattr(restored, name), getattr(world, name)) for name in GRIDS)
    assert props_by_cell(restored) == props_by_cell(world)
    fresh = FireSimulation.for_world(world)
    assert np.array_equal(simulation.state, fresh.state) and np.array_equal(simulation.fuel, fresh.fuel)


@pytest.mark.parametrize("terrain", [t for t in Terrain if t not in VEGETATION and t != Terrain.FIREBREAK])
def test_incompatible_terrain_is_refused(one_world, terrain):
    simulation, cells = FireSimulation.for_world(one_world), cells_of(one_world, terrain)
    assert cells and all(building_problem(one_world, simulation, cell) for cell in cells)
    assert build_firebreaks(one_world, simulation, cells) == (one_world, {})


def test_burning_and_burned_cells_are_refused_and_nothing_grows_back_during_a_fire(one_world):
    simulation = FireSimulation.for_world(one_world)
    first, free, third = cells_of(one_world, Terrain.DENSE_FOREST)[0], *cells_of(one_world, Terrain.DENSE_FOREST)[-2:]
    simulation.ignite(*first)
    assert "on fire" in building_problem(one_world, simulation, first)
    advance(simulation, 20)
    assert "burned" in building_problem(one_world, simulation, first)
    world, changed = build_firebreaks(one_world, simulation, [first, free])
    assert set(changed) == {free}
    assert "Reset" in removal_problem(world, simulation, free) and remove_firebreaks(world, simulation, [free]) == (world, {})
    assert "no firebreak" in removal_problem(world, simulation, third)
    simulation.reset()
    assert removal_problem(world, simulation, free) is None


def test_building_during_a_fire_changes_nothing_else(one_world):
    fires = [FireSimulation.for_world(one_world) for _ in range(2)]
    for fire in fires:
        fire.ignite(*cells_of(one_world, Terrain.DENSE_FOREST)[100])
        advance(fire, 15)
    far = [cell for cell in cells_of(one_world, *VEGETATION) if fires[0].state_at(*cell) == FireState.UNBURNED][-1]
    build_firebreaks(one_world, fires[0], [far])
    different = np.argwhere(fires[0].state != fires[1].state).tolist()
    assert different == [[far[1], far[0]]] and fires[0].tick == fires[1].tick
    others = np.ones(fires[0].state.shape, dtype=bool)
    others[far[1], far[0]] = False
    assert np.array_equal(fires[0].fuel[others], fires[1].fuel[others])


def test_a_closed_line_stops_every_fire(one_world):
    """A ring around the fire, one cell wide and also closed at its corners, even in extreme weather."""
    forest = [cell for cell in cells_of(one_world, *FOREST_TYPES) if 8 < cell[0] < 50 and 8 < cell[1] < 30]
    for col, row in forest[::60]:
        corners = [(col - 4, row), (col, row - 4), (col + 4, row), (col, row + 4), (col - 4, row)]
        ring = []
        for (x0, y0), (x1, y1) in zip(corners, corners[1:]):
            ring += [(x0 + (x1 - x0) // 4 * i, y0 + (y1 - y0) // 4 * i) for i in range(4)]
        ring = without_gaps(ring + ring[:1])
        simulation = FireSimulation.for_world(one_world, weather=WEATHER_PRESETS["Extreme"])
        world, _ = build_firebreaks(one_world, simulation, ring)
        simulation.ignite(col, row)
        while simulation.is_active:
            simulation.step()
        rows, cols = np.nonzero(simulation.state == FireState.BURNED)
        assert len(rows) and (abs(rows - row) + abs(cols - col)).max() < 5
        assert all(simulation.state_at(*cell) in (FireState.CLEARED, FireState.NON_FLAMMABLE) for cell in ring)


def test_lines_are_closed_where_they_touch_only_at_a_corner():
    assert without_gaps([]) == [] and without_gaps([(3, 3)]) == [(3, 3)]
    assert without_gaps([(0, 0), (1, 0), (2, 1)]) == [(0, 0), (1, 0), (2, 0), (2, 1)]


def test_state_and_tools_follow_the_same_rules(one_world):
    state = AppState(one_world)
    cells = cells_of(one_world, Terrain.SPARSE_FOREST)[:3]
    old = state.statistics
    assert not state.unsaved and FIREBREAK.problem(state, cells[0]) is None and RESTORE.problem(state, cells[0])
    assert set(FIREBREAK.draw(state, cells)) == set(cells) and state.unsaved
    assert state.statistics.cells[Terrain.FIREBREAK] == 3 and state.statistics.trees < old.trees
    assert FIREBREAK.draw(state, cells) == {} and "already" in FIREBREAK.problem(state, cells[0])
    assert (FIREBREAK.summary(1), FIREBREAK.summary(3)) == ("Firebreak: 1 cell cleared", "Firebreak: 3 cells cleared")
    assert set(RESTORE.draw(state, cells)) == set(cells) and state.statistics == old


# --- Live statistics ---------------------------------------------------------------------------------

def test_live_statistics_are_right_at_every_tick(one_world):
    """Counted again with plain loops, during a fire with firebreaks."""
    simulation = FireSimulation.for_world(one_world, weather=WEATHER_PRESETS["Windy"])
    start = live_statistics(one_world, simulation)
    assert start.trees_at_start == start.trees_remaining == len(one_world.trees) and start.buildings == len(one_world.houses)
    assert start.burned_share == start.spread_rate == start.minutes == 0 and start.buildings_remaining == start.buildings
    world, _ = build_firebreaks(one_world, simulation, cells_of(one_world, *FOREST_TYPES)[300:315])
    removed = len(one_world.trees) - len(world.trees)
    caught, unburned = [], np.count_nonzero(simulation.state == FireState.UNBURNED)
    combustible = unburned
    for cell in cells_of(world, *FOREST_TYPES)[::300]:
        simulation.ignite(*cell)
    unburned = np.count_nonzero(simulation.state == FireState.UNBURNED)
    while simulation.is_active:
        simulation.step()
        now = np.count_nonzero(simulation.state == FireState.UNBURNED)
        caught.append(unburned - now)
        unburned = now
        live = live_statistics(world, simulation)
        count = dict.fromkeys(FireState, 0)
        trees = dict.fromkeys(FireState, 0)
        for tree in world.trees:
            trees[simulation.state_at(int(tree.x), int(tree.y))] += 1
        for value in simulation.state.ravel().tolist():
            count[FireState(value)] += 1
        assert (live.trees_remaining, live.trees_burned) == (trees[FireState.UNBURNED], trees[FireState.BURNED])
        assert live.trees_at_start == start.trees_at_start
        assert live.trees_at_start == live.trees_remaining + live.trees_burning + live.trees_burned + live.trees_cleared
        assert live.trees_cleared == removed and live.firebreak_cells == 15
        assert (live.burning_cells, live.burned_cells) == (count[FireState.BURNING], count[FireState.BURNED])
        assert live.active_cells == sum(count[s] for s in (FireState.IGNITING, FireState.BURNING, FireState.SMOLDERING))
        assert live.combustible_cells == combustible and live.burned_share == live.burned_cells / combustible
        status = [simulation.damage.status(i) for i in range(len(world.houses))] if hasattr(simulation.damage, "status") else None
        if status:
            assert live.buildings_affected == sum(s != HouseStatus.INTACT for s in status)
        assert live.buildings_remaining + live.buildings_destroyed == live.buildings
        assert live.spread_rate == pytest.approx(sum(caught[-RATE_TICKS:]) / len(caught[-RATE_TICKS:]))
        assert live.forest_at_start == start.forest_at_start >= live.forest_remaining
    assert live.active_cells == live.trees_burning == 0 and live.burned_cells > 200 and live.buildings_affected > 0
    assert live.elapsed_time == f"{simulation.tick // 60} h {simulation.tick % 60:02d} min"


def test_statistics_of_the_state_follow_every_change(one_world):
    state = AppState(one_world)
    first = state.live
    assert state.live is first  # not counted again while nothing happens
    cell = cells_of(one_world, *FOREST_TYPES)[50]
    state.ignite(*cell)
    assert state.live.active_cells == 1
    state.build_firebreaks([cells_of(one_world, *FOREST_TYPES)[-1]])
    assert state.live.firebreak_cells == 1
    state.fire.simulation.step()
    assert state.live.tick == 1
