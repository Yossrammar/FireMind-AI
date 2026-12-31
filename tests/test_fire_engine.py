"""The Cellular Automata engine on its own. Nothing in this file uses pygame."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import ACTIVE_STATES, NON_FLAMMABLE_TERRAIN, FireParameters, FireState
from firemind.simulation.runner import SimulationRunner
from firemind.simulation.spread import count_neighbours, uniform_spread
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import House

ALWAYS = FireParameters(spread_probability=1.0)
NEVER = FireParameters(spread_probability=0.0)
TIMED = {FireState.IGNITING: 2, FireState.BURNING: 8, FireState.SMOLDERING: 4}


def forest(rows=9, cols=9) -> np.ndarray:
    return np.full((rows, cols), Terrain.DENSE_FOREST, dtype=np.uint8)


def run(simulation, ticks):
    for _ in range(ticks):
        simulation.step()


def first_forest_cell(world) -> tuple[int, int]:
    row, col = np.argwhere(np.isin(world.terrain, FOREST_TYPES))[0]
    return int(col), int(row)


def test_engine_does_not_need_pygame():
    code = ("import sys; from firemind.simulation.runner import SimulationRunner;"
            "from firemind.world.generator import generate_world; from firemind.simulation.engine import FireSimulation;"
            "FireSimulation.for_world(generate_world(1)).step(); assert 'pygame' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent, check=True, timeout=60)


# --- States and durations -------------------------------------------------------------

def test_required_default_parameters():
    p = FireParameters()
    assert (p.spread_probability, p.igniting_ticks, p.burning_ticks, p.smoldering_ticks, p.ticks_per_second) == \
        (0.30, 2, 8, 4, 5)


@pytest.mark.parametrize("wrong", [{"spread_probability": 1.1}, {"spread_probability": -0.1}, {"burning_ticks": 0},
                                   {"ticks_per_second": 0}, {"house_strength": 0}])
def test_impossible_parameters_are_rejected(wrong):
    with pytest.raises(ValueError):
        FireParameters(**wrong)


@pytest.mark.parametrize("durations", [(2, 8, 4), (1, 1, 1), (3, 5, 7)])
def test_a_cell_passes_through_all_states_for_the_right_time(durations):
    parameters = FireParameters(0.0, *durations)
    simulation = FireSimulation(forest(), parameters=parameters)
    assert simulation.ignite(4, 4)
    history = []
    for _ in range(sum(durations) + 5):
        history.append((simulation.state_at(4, 4), int(simulation.ticks_in_state[4, 4])))
        simulation.step()
    expected = [(state, tick) for state, duration in zip(ACTIVE_STATES, durations) for tick in range(duration)]
    expected += [(FireState.BURNED, tick) for tick in range(5)]
    assert history == expected


def test_a_cell_ignited_by_fire_has_the_same_durations():
    simulation = FireSimulation(forest(1, 2), parameters=ALWAYS)
    simulation.ignite(0, 0)
    history = []
    for _ in range(20):
        simulation.step()
        history.append(simulation.state_at(1, 0))
    assert {state: history.count(state) for state in TIMED} == TIMED
    assert history[-1] == FireState.BURNED


# --- Spread ---------------------------------------------------------------------------------

def test_fire_reaches_all_eight_neighbours_and_nothing_else():
    simulation = FireSimulation(forest(), parameters=ALWAYS)
    simulation.ignite(4, 4)
    run(simulation, 2)
    assert simulation.state_at(4, 4) == FireState.BURNING
    assert np.count_nonzero(simulation.state == FireState.IGNITING) == 0  # an igniting cell spreads nothing
    simulation.step()
    ring = np.zeros((9, 9), bool)
    ring[3:6, 3:6] = True
    ring[4, 4] = False
    assert np.array_equal(simulation.state == FireState.IGNITING, ring)


def test_no_chain_reaction_within_one_tick():
    """Even with probability 1 and one-tick ignition, fire advances one cell at a time."""
    simulation = FireSimulation(forest(1, 12), parameters=FireParameters(1.0, 1, 8, 4))
    simulation.ignite(0, 0)
    for tick in range(1, 20):
        before = simulation.state.copy()
        simulation.step()
        new = (before == FireState.UNBURNED) & (simulation.state != FireState.UNBURNED)
        assert not (new & (count_neighbours(before == FireState.BURNING) == 0)).any()
        assert np.count_nonzero(new) <= 1
        assert (simulation.state[new] == FireState.IGNITING).all()


@pytest.mark.parametrize("state", [s for s in FireState if s != FireState.BURNING])
def test_only_burning_cells_spread(state):
    grid = np.full((3, 3), FireState.UNBURNED, dtype=np.uint8)
    grid[1, 1] = state
    assert not uniform_spread(grid, ALWAYS).any()
    grid[1, 1] = FireState.BURNING
    assert uniform_spread(grid, ALWAYS).sum() == 8


def test_probability_of_several_burning_neighbours():
    grid = np.full((3, 3), FireState.UNBURNED, dtype=np.uint8)
    for burning, cell in enumerate(np.ndindex(3, 3)):
        if cell == (1, 1) or burning > 3:
            break
        assert uniform_spread(grid, FireParameters())[1, 1] == pytest.approx(1 - 0.7 ** burning)
        grid[cell] = FireState.BURNING


def test_measured_spread_matches_30_percent():
    """10,000 separate pairs of cells: a burning one next to an unburned one."""
    terrain = np.full((10_000, 2), Terrain.GRASS, dtype=np.uint8)
    terrain[1::2] = Terrain.WATER  # keeps the pairs apart
    simulation = FireSimulation(terrain, seed=5)
    simulation.state[::2, 0] = FireState.BURNING
    simulation.step()
    share = np.mean(simulation.state[::2, 1] == FireState.IGNITING)
    assert share == pytest.approx(0.30, abs=0.03)  # more than four standard deviations


def test_spread_model_can_be_replaced():
    """A later model only has to return one probability per cell."""
    def only_to_the_right(state, parameters):
        probability = np.zeros(state.shape)
        probability[:, 1:] = state[:, :-1] == FireState.BURNING
        return probability

    simulation = FireSimulation(forest(3, 6), spread=only_to_the_right)
    simulation.ignite(2, 1)
    run(simulation, 60)
    assert np.argwhere(simulation.state == FireState.BURNED).tolist() == [[1, 2], [1, 3], [1, 4], [1, 5]]


# --- Protected cells --------------------------------------------------------------------------

@pytest.mark.parametrize("terrain", Terrain)
def test_which_terrain_can_burn(terrain):
    grid = forest(3, 3)
    grid[1, 1] = terrain
    simulation = FireSimulation(grid, parameters=ALWAYS)
    protected = terrain in (Terrain.WATER, Terrain.ROCK, Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING, Terrain.FIREBREAK)
    start = FireState.CLEARED if terrain == Terrain.FIREBREAK else FireState.NON_FLAMMABLE
    assert (terrain in NON_FLAMMABLE_TERRAIN) == protected
    assert simulation.state_at(1, 1) == (start if protected else FireState.UNBURNED)
    simulation.ignite(0, 0)
    run(simulation, 60)
    assert simulation.state_at(1, 1) == (start if protected else FireState.BURNED)
    assert simulation.ignite(1, 1) is False
    assert grid[1, 1] == terrain  # the terrain itself never changes


def test_cleared_cells_stop_the_fire():
    simulation = FireSimulation(forest(5, 9), parameters=ALWAYS)
    assert all(simulation.clear(4, row) for row in range(5))
    assert not simulation.ignite(4, 2)
    simulation.ignite(0, 2)
    run(simulation, 80)
    assert (simulation.state[:, :4] == FireState.BURNED).all()
    assert (simulation.state[:, 4] == FireState.CLEARED).all()
    assert (simulation.state[:, 5:] == FireState.UNBURNED).all()


def test_only_unburned_cells_can_be_ignited_or_cleared():
    simulation = FireSimulation(forest(1, 1), parameters=NEVER)
    assert simulation.ignite(0, 0)
    for _ in range(16):  # igniting, burning, smoldering, burned
        before = simulation.state.copy()
        assert not simulation.ignite(0, 0) and not simulation.clear(0, 0)
        assert np.array_equal(simulation.state, before)
        simulation.step()
    assert simulation.state_at(0, 0) == FireState.BURNED


# --- Boundaries -----------------------------------------------------------------------------------

@pytest.mark.parametrize("col, row, neighbours", [(0, 0, 3), (6, 0, 3), (0, 4, 3), (6, 4, 3),
                                                  (3, 0, 5), (3, 4, 5), (0, 2, 5), (6, 2, 5), (3, 2, 8)])
def test_corners_and_edges_do_not_wrap_around(col, row, neighbours):
    simulation = FireSimulation(forest(5, 7), parameters=ALWAYS)
    simulation.ignite(col, row)
    run(simulation, 3)
    caught = np.argwhere(simulation.state == FireState.IGNITING)
    assert len(caught) == neighbours
    assert (np.abs(caught - (row, col)).max(axis=1) == 1).all()


@pytest.mark.parametrize("cell", [(-1, 0), (0, -1), (9, 0), (0, 9)])
def test_cells_outside_the_map_are_rejected(cell):
    simulation = FireSimulation(forest())
    with pytest.raises(IndexError):
        simulation.ignite(*cell)


# --- Reproducibility and reset ------------------------------------------------------------------------

@pytest.mark.parametrize("size", MapSize)
def test_fire_on_real_maps_of_every_size(size):
    world = generate_world(8, MapConfig(size=size))
    terrain = world.terrain.copy()
    simulation = FireSimulation.for_world(world)
    assert simulation.state.shape == (world.rows, world.cols)
    simulation.ignite(*first_forest_cell(world))
    for _ in range(2000):
        simulation.step()
        assert sum(simulation.statistics().cells.values()) == world.terrain.size
        if not simulation.is_active:
            break
    assert not simulation.is_active
    protected = np.isin(terrain, NON_FLAMMABLE_TERRAIN)
    assert np.array_equal(simulation.state == FireState.NON_FLAMMABLE, protected)
    assert simulation.statistics().cells[FireState.BURNED] > 50
    assert np.array_equal(world.terrain, terrain)


def record(simulation, cell, ticks=40):
    simulation.ignite(*cell)
    grids = []
    for tick in range(ticks):
        simulation.step()
        if tick == 10:
            simulation.ignite(8, 8)  # a second fire at a fixed tick
        grids.append(np.stack((simulation.state, simulation.ticks_in_state)))
    return np.stack(grids)


def test_same_seed_gives_the_same_fire_and_another_seed_does_not():
    first, second, other = (record(FireSimulation(forest(20, 20), seed=seed), (3, 3)) for seed in (4, 4, 5))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_reset_restores_the_start_and_allows_an_identical_replay():
    world = generate_world(8)
    simulation = FireSimulation.for_world(world)
    start = simulation.state.copy()
    house = world.houses[0]
    cell = first_forest_cell(world)
    first = record(simulation, cell)
    simulation.clear(*np.argwhere(simulation.state == FireState.UNBURNED)[-1][::-1])
    simulation.damage.add_heat(np.ones(world.terrain.shape, bool))
    simulation.reset()
    assert np.array_equal(simulation.state, start) and not simulation.ticks_in_state.any()
    assert simulation.tick == 0 and not simulation.is_active
    assert simulation.damage.status_at(house.col, house.row) == HouseStatus.INTACT
    assert np.array_equal(record(simulation, cell), first)


# --- Village damage ---------------------------------------------------------------------------------------

def village(strength=24):
    """Two houses in two villages, far apart, on a meadow."""
    terrain = np.full((9, 20), Terrain.GRASS, dtype=np.uint8)
    houses = (House(2, 3, 2, 2, 0), House(15, 3, 2, 3, 0))
    for h in houses:
        terrain[h.row:h.row + h.rows, h.col:h.col + h.cols] = Terrain.BUILDING
    return FireSimulation(terrain, houses, ((3.0, 4.0), (16.0, 4.0)),
                          parameters=FireParameters(0.0, house_strength=strength))


def test_house_takes_damage_only_from_burning_neighbours():
    simulation = village()
    simulation.ignite(1, 2)  # touches the corner of the first house
    simulation.ignite(6, 4)  # two cells away
    run(simulation, 2)
    assert simulation.damage.heat.tolist() == [0, 0]  # igniting cells do no damage
    run(simulation, 30)
    assert simulation.damage.heat.tolist() == [8, 0]  # one neighbour, burning for eight ticks
    assert simulation.damage.status_at(2, 3) == HouseStatus.DAMAGED
    assert simulation.damage.status_at(15, 5) == HouseStatus.INTACT
    assert simulation.damage.status_at(0, 0) is None
    assert simulation.state_at(2, 3) == FireState.NON_FLAMMABLE


def test_enough_fire_destroys_a_house_and_villages_are_counted_separately():
    simulation = village(strength=24)
    for col in (1, 2, 3):
        simulation.ignite(col, 2)
    run(simulation, 9)
    assert simulation.damage.status(0) == HouseStatus.DAMAGED  # 3 cells x 7 ticks = 21
    simulation.step()
    assert simulation.damage.status(0) == HouseStatus.DESTROYED  # 24
    assert simulation.damage.count(village=0)[HouseStatus.DESTROYED] == 1
    assert simulation.damage.count(village=1) == {HouseStatus.INTACT: 1, HouseStatus.DAMAGED: 0, HouseStatus.DESTROYED: 0}
    assert sum(simulation.statistics().houses.values()) == 2


# --- Time -----------------------------------------------------------------------------------------------------

def frames(fps, seconds):
    return [1 / fps] * (fps * seconds)


UNEVEN = np.random.default_rng(3).uniform(0.001, 0.1, 500)
UNEVEN = (UNEVEN * 6 / UNEVEN.sum()).tolist()  # irregular frames, also six seconds in total


@pytest.mark.parametrize("durations", [frames(10, 6), frames(24, 6), frames(30, 6), frames(144, 6), frames(240, 6),
                                       UNEVEN], ids=["10", "24", "30", "144", "240", "uneven"])
def test_result_does_not_depend_on_the_frame_rate(durations):
    def play(durations):
        runner = SimulationRunner(FireSimulation(forest(30, 30), seed=2))
        runner.simulation.ignite(15, 15)
        runner.toggle()
        for dt in durations:
            runner.advance(dt)
        return runner.simulation

    reference, simulation = play(frames(60, 6)), play(durations)
    assert reference.tick == simulation.tick == 30  # six seconds with five ticks each
    assert np.array_equal(reference.state, simulation.state)
    assert np.array_equal(reference.ticks_in_state, simulation.ticks_in_state)


def test_pause_step_and_reset():
    runner = SimulationRunner(FireSimulation(forest()))
    assert runner.paused  # starts paused
    runner.advance(10)
    assert runner.simulation.tick == 0
    assert runner.step_once() and runner.simulation.tick == 1
    runner.toggle()
    assert not runner.step_once() and runner.simulation.tick == 1  # single steps only while paused
    runner.advance(1)
    assert runner.simulation.tick == 6
    runner.reset()
    assert runner.paused and runner.simulation.tick == 0


def test_simulation_pauses_when_the_fire_is_out():
    runner = SimulationRunner(FireSimulation(forest(1, 1)))
    runner.simulation.ignite(0, 0)
    runner.toggle()
    runner.advance(60)
    assert runner.paused and runner.simulation.tick == 2 + 8 + 4
