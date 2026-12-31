"""Independent validation of the fire simulation. Nothing in this file uses pygame.

ReferenceFire is a second simulator, written only from the rules in the README. It uses plain
Python lists and loops and shares no code with the engine. Both must agree on every cell at
every tick in 60 complete fires on different maps. A mistake would have to be made twice, in
two different ways, to stay unnoticed.
"""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireParameters, FireState
from firemind.simulation.runner import SimulationRunner
from firemind.simulation.weather import Weather, WindDirection
from firemind.world.environment import Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import MapGenerationError, MapSize, preset_config
from firemind.world.terrain import Terrain
from firemind.world.world_map import House

SCENARIOS = range(60)
LONGEST_FIRE = 3000  # ticks; every fire must be out long before


class ReferenceFire:
    """The rules, written down as directly as possible: slow, but easy to check by reading."""

    # vegetation: (how easily it catches fire, how many ticks it burns)
    FUEL = {"GRASS": (1.25, 4), "BUSH": (1.1, 6), "SPARSE_FOREST": (1.0, 8), "DENSE_FOREST": (0.9, 12)}
    # where the wind comes from, in degrees clockwise from north
    COMPASS = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}

    def __init__(self, world, weather):
        names = [[Terrain(int(value)).name for value in row] for row in world.terrain]
        self.fuel = [[self.FUEL.get(name, (0, 0)) for name in row] for row in names]
        self.air = 2.718281828459045 ** (0.03 * (weather.temperature - 20) - 0.02 * (weather.humidity - 40))
        self.wind, self.speed = self.COMPASS.get(weather.wind.name), weather.wind_speed
        self.rows, self.cols = world.rows, world.cols
        self.state = [["unburned" if name in self.FUEL else "protected" for name in row] for row in names]
        self.age = [[0] * self.cols for _ in range(self.rows)]
        self.houses = [(h.row, h.col, h.rows, h.cols) for h in world.houses]
        self.heat = [0] * len(self.houses)
        self.random = np.random.default_rng(world.seed)

    def change(self, col, row, new):
        if self.state[row][col] == "unburned":
            self.state[row][col], self.age[row][col] = new, 0

    def chance(self, r, c, r2, c2):
        """That a burning cell (r, c) ignites its neighbour (r2, c2) within one tick."""
        wind = 1.0
        if self.wind is not None:
            direction = math.degrees(math.atan2(c2 - c, r - r2))  # of the fire, clockwise from north
            wind = 2.718281828459045 ** (self.speed / 40 * math.cos(math.radians(direction - self.wind - 180)))
        return min(0.9, 0.3 * self.fuel[r2][c2][0] * self.air * wind)

    def tick(self):
        chance = self.random.random((self.rows, self.cols)).tolist()  # one number per cell, row by row
        burning = [(r, c) for r in range(self.rows) for c in range(self.cols) if self.state[r][c] == "burning"]
        safe: dict[tuple[int, int], float] = {}  # chance that no neighbour ignites the cell
        for r, c in burning:
            for r2 in (r - 1, r, r + 1):
                for c2 in (c - 1, c, c + 1):
                    if (r2, c2) != (r, c) and 0 <= r2 < self.rows and 0 <= c2 < self.cols:
                        safe[r2, c2] = safe.get((r2, c2), 1.0) * (1 - self.chance(r, c, r2, c2))

        # Collect all changes first and apply them together: every decision uses the old grid.
        changes = []
        for (r, c), no_fire in safe.items():
            if self.state[r][c] == "unburned" and chance[r][c] < 1 - no_fire:
                changes.append((r, c, "igniting"))
        for r in range(self.rows):
            for c in range(self.cols):
                self.age[r][c] += 1
                for now, duration, after in (("igniting", 2, "burning"), ("burning", self.fuel[r][c][1], "smoldering"),
                                             ("smoldering", 4, "burned")):
                    if self.state[r][c] == now and self.age[r][c] == duration:
                        changes.append((r, c, after))
        for r, c, new in changes:
            self.state[r][c], self.age[r][c] = new, 0
        for i, (row, col, rows, cols) in enumerate(self.houses):
            touching = sum(row - 1 <= r <= row + rows and col - 1 <= c <= col + cols for r, c in burning)
            self.heat[i] = min(24, self.heat[i] + touching)


# The numbers of the engine, spelled out here so that a changed number is noticed as well.
CODES = {"unburned": 0, "igniting": 1, "burning": 2, "smoldering": 3, "burned": 4, "cleared": 5, "protected": 6}


@lru_cache(maxsize=None)  # only read, so several tests can share the maps
def scenario(number):
    """A map and a list of actions {tick: [(kind, col, row), ...]}, both different for every number."""
    config = preset_config(list(Environment)[number % len(Environment)], list(MapSize)[number % 3])
    rng = np.random.default_rng((number, 77))
    config = replace(config, rivers=int(rng.integers(0, 3)), roads=int(rng.integers(0, 3)), villages=int(rng.integers(0, 3)))
    for attempt in range(20):  # some seeds have no room for the wanted villages
        try:
            world = generate_world(1000 + 37 * number + attempt, config)
            break
        except MapGenerationError:
            continue
    burnable = np.argwhere(np.isin(world.terrain, (Terrain.GRASS, Terrain.BUSH, Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST)))

    def cells(count):
        return [(int(c), int(r)) for r, c in burnable[rng.choice(len(burnable), count, replace=False)]]

    actions = {0: [("igniting", *cell) for cell in cells(1 + number % 10)]}  # 1 to 10 simultaneous fires
    for tick in rng.integers(3, 40, number % 4):
        actions.setdefault(int(tick), []).extend(("igniting", *cell) for cell in cells(2))
    if number % 5 == 0:  # a firebreak through the whole map
        column = world.cols // 2
        actions[0] += [("cleared", c, row) for row in range(world.rows) for c in (column, column + 1)]
    return world, actions


def weather_of(number):
    """Every scenario has its own weather; all wind directions and extreme values appear."""
    rng = np.random.default_rng((number, 78))
    return Weather(list(WindDirection)[number % 9], int(rng.integers(0, 61)), int(rng.integers(0, 46)), int(rng.integers(5, 71)))


def play(simulation, actions, ticks=None) -> bytes:
    """Run a fire until it is out (or for a number of ticks); returns a record of every tick."""
    history = []
    while (simulation.tick <= max(actions) or simulation.is_active) if ticks is None else simulation.tick < ticks:
        for kind, col, row in actions.get(simulation.tick, ()):
            (simulation.ignite if kind == "igniting" else simulation.clear)(col, row)
        simulation.step()
        history += [simulation.state.tobytes(), simulation.ticks_in_state.tobytes(), simulation.damage.heat.tobytes()]
        assert simulation.tick < LONGEST_FIRE
    return b"".join(history)


# --- Complete fires on 60 maps -------------------------------------------------------------------

@pytest.mark.parametrize("number", SCENARIOS)
def test_engine_agrees_with_the_reference(number):
    world, actions = scenario(number)
    terrain = world.terrain.copy()
    weather = weather_of(number)
    simulation, reference = FireSimulation.for_world(world, weather=weather), ReferenceFire(world, weather)
    start = simulation.state.copy()
    while simulation.tick <= max(actions) or simulation.is_active:
        for kind, col, row in actions.get(simulation.tick, ()):
            (simulation.ignite if kind == "igniting" else simulation.clear)(col, row)
            reference.change(col, row, kind)
        simulation.step()
        reference.tick()
        expected = np.array([[CODES[state] for state in row] for row in reference.state])
        assert np.array_equal(simulation.state, expected), f"states differ at tick {simulation.tick}"
        assert np.array_equal(simulation.ticks_in_state, reference.age), f"durations differ at tick {simulation.tick}"
        assert simulation.damage.heat.tolist() == reference.heat, f"houses differ at tick {simulation.tick}"
        assert simulation.tick < LONGEST_FIRE

    # The fire is out: nothing changes any more, and the terrain was never touched.
    final = simulation.state.copy(), simulation.damage.heat.copy()
    for _ in range(5):
        simulation.step()
    assert np.array_equal(simulation.state, final[0]) and np.array_equal(simulation.damage.heat, final[1])
    assert np.count_nonzero(final[0] == FireState.BURNED) > 0
    assert np.array_equal(world.terrain, terrain)

    # Reset brings back the start, and the same inputs lead to the same fire.
    simulation.reset()
    assert np.array_equal(simulation.state, start) and not simulation.damage.heat.any()
    replay = play(simulation, actions)
    assert replay == play(FireSimulation.for_world(world, weather=weather), actions)
    assert np.array_equal(simulation.state, final[0])


def test_scenarios_cover_all_sizes_environments_and_inputs():
    worlds, actions = zip(*map(scenario, SCENARIOS))
    assert {(w.cols, w.rows) for w in worlds} == {(size.cols, size.rows) for size in MapSize}
    assert {w.config.environment for w in worlds} == set(Environment)
    assert len({w.seed for w in worlds}) == len(SCENARIOS) >= 50
    assert any(w.bridges for w in worlds) and any(w.houses for w in worlds)
    assert any(len(a) > 1 for a in actions)  # further ignitions during the fire


# --- Geometry with certain spread ------------------------------------------------------------------

def test_fire_from_every_cell_arrives_when_it_must():
    """With probability 1 the fire needs three ticks per cell in all eight directions:
    two ticks igniting, then the first tick of burning reaches the neighbours."""
    rows, cols = 5, 7
    y, x = np.indices((rows, cols))
    for row, col in np.ndindex(rows, cols):  # includes all corners and edges
        simulation = FireSimulation(np.full((rows, cols), Terrain.GRASS), parameters=FireParameters(1.0))
        simulation.ignite(col, row)
        arrival = np.where(simulation.state == FireState.IGNITING, 0, -1)
        for tick in range(1, 40):
            simulation.step()
            arrival[(arrival < 0) & (simulation.state == FireState.IGNITING)] = tick
        assert np.array_equal(arrival, 3 * np.maximum(np.abs(y - row), np.abs(x - col)))


@pytest.mark.parametrize("barrier", [Terrain.WATER, Terrain.ROCK, Terrain.ROAD, Terrain.BRIDGE])
def test_barriers_stop_the_fire_but_diagonal_gaps_do_not(barrier):
    terrain = np.full((9, 9), Terrain.GRASS)
    terrain[:, 4] = barrier
    straight = FireSimulation(terrain, parameters=FireParameters(1.0))
    straight.ignite(0, 4)
    play(straight, {0: []}, 100)
    assert (straight.state[:, :4] == FireState.BURNED).all() and (straight.state[:, 5:] == FireState.UNBURNED).all()
    # The Moore neighbourhood contains the diagonals: a thin diagonal line of cells does not close the gap.
    terrain = np.full((9, 9), Terrain.GRASS)
    np.fill_diagonal(terrain, barrier)
    diagonal = FireSimulation(terrain, parameters=FireParameters(1.0))
    diagonal.ignite(0, 8)
    play(diagonal, {0: []}, 100)
    assert np.count_nonzero(diagonal.state == FireState.BURNED) == 72


def test_simultaneous_fires_do_not_depend_on_the_order_of_ignition():
    cells = [(1, 1), (18, 2), (10, 10), (0, 19), (19, 19), (11, 10)]
    records = []
    for order in (cells, cells[::-1], cells[3:] + cells[:3]):
        simulation = FireSimulation(np.full((20, 20), Terrain.BUSH), seed=6)
        assert all(simulation.ignite(*cell) for cell in order)
        assert np.count_nonzero(simulation.state == FireState.IGNITING) == len(cells)
        records.append(play(simulation, {0: []}))
    assert records[0] == records[1] == records[2]


# --- Houses ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("house, neighbours", [(House(0, 0, 2, 2, 0), 5), (House(6, 5, 2, 3, 0), 6), (House(3, 0, 3, 2, 0), 9),
                                               (House(3, 3, 2, 2, 0), 12), (House(2, 2, 3, 3, 0), 16)])
def test_every_burning_neighbour_heats_a_house_even_at_the_map_border(house, neighbours):
    terrain = np.full((8, 8), Terrain.GRASS)
    terrain[house.row:house.row + house.rows, house.col:house.col + house.cols] = Terrain.BUILDING
    simulation = FireSimulation(terrain, (house,), ((4.0, 4.0),), parameters=FireParameters(0.0, house_strength=100))
    for row, col in np.ndindex(8, 8):
        simulation.ignite(col, row)  # everything burns for eight ticks at the same time
    heat = [0]
    while simulation.is_active:
        simulation.step()
        heat.append(int(simulation.damage.heat[0]))
    assert heat == [0, 0, 0] + [min(100, neighbours * tick) for tick in range(1, 9)] + [min(100, neighbours * 8)] * 4
    expected = HouseStatus.DESTROYED if neighbours * 8 >= 100 else HouseStatus.DAMAGED
    assert simulation.damage.status(0) == expected


# --- Running, pausing and stepping -------------------------------------------------------------------------

def new_runner(shape=(25, 25), parameters=FireParameters()) -> SimulationRunner:
    runner = SimulationRunner(FireSimulation(np.full(shape, Terrain.SPARSE_FOREST), seed=11, parameters=parameters))
    runner.simulation.ignite(shape[1] // 2, shape[0] // 2)
    return runner


def test_pausing_and_stepping_at_any_moment_changes_nothing():
    plain, runner = new_runner().simulation, new_runner()
    rng = np.random.default_rng(5)
    while runner.simulation.tick < 60:
        action = rng.integers(3)
        if action == 0:
            runner.toggle()
        elif action == 1:
            runner.step_once()
        else:
            runner.advance(float(rng.uniform(0, 0.4)))
        while plain.tick < runner.simulation.tick:
            plain.step()
        assert np.array_equal(plain.state, runner.simulation.state)
        assert np.array_equal(plain.ticks_in_state, runner.simulation.ticks_in_state)


def test_pause_keeps_the_part_of_the_tick_that_has_passed():
    runner = new_runner()
    runner.toggle()
    runner.advance(0.15)
    runner.toggle()
    runner.advance(100)
    assert runner.simulation.tick == 0
    runner.toggle()
    runner.advance(0.04)
    assert runner.simulation.tick == 0
    runner.advance(0.01)
    assert runner.simulation.tick == 1  # 0.15 s + 0.05 s


def test_long_runs_lose_no_time():
    """Rounding errors of 72,000 frames must not add up to a missing tick."""
    runner = new_runner((1, 1))
    runner.simulation.parameters = FireParameters(burning_ticks=10**6)
    runner.simulation._transitions[FireState.BURNING] = (FireState.SMOLDERING, 10**6)  # burns all the time
    runner.toggle()
    for _ in range(120 * 600):
        runner.advance(1 / 120)
    assert runner.simulation.tick == 3000


def test_speed_changes_only_the_tempo():
    records = []
    for ticks_per_second in (1, 5, 40):
        runner = new_runner(parameters=FireParameters(ticks_per_second=ticks_per_second))
        runner.toggle()
        while not runner.paused:
            runner.advance(1 / 60)
        records.append((runner.simulation.tick, runner.simulation.state.tobytes()))
    assert records[0] == records[1] == records[2]


def test_a_second_fire_starts_at_normal_speed():
    """Regression: time left over when a fire went out was used up by the next fire at once."""
    runner = SimulationRunner(FireSimulation(np.array([[Terrain.GRASS, Terrain.WATER, Terrain.GRASS]])))
    runner.simulation.ignite(0, 0)
    runner.toggle()
    runner.advance(60)  # far more time than the 14 ticks this fire needs
    assert runner.paused and runner.simulation.tick == 14
    runner.simulation.ignite(2, 0)
    runner.toggle()
    runner.advance(0.19)
    assert runner.simulation.tick == 14
    runner.advance(0.01)
    assert runner.simulation.tick == 15
