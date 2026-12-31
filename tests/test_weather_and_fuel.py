"""Wind, temperature, humidity and the different kinds of vegetation. Nothing in this file uses pygame."""

from dataclasses import replace

import numpy as np
import pytest

from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireParameters, FireState
from firemind.simulation.fuel import FUEL_TYPES, SMOLDERING_SHARE
from firemind.simulation.spread import MAX_NEIGHBOUR_PROBABILITY
from firemind.simulation.weather import NORMAL, WEATHER_PRESETS, Weather, WindDirection, preset_name
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, preset_config
from firemind.world.environment import Environment
from firemind.world.terrain import VEGETATION, Terrain

SIZE = 41
MIDDLE = SIZE // 2
TOWARDS = {WindDirection.N: (0, 1), WindDirection.NE: (-1, 1), WindDirection.E: (-1, 0), WindDirection.SE: (-1, -1),
           WindDirection.S: (0, -1), WindDirection.SW: (1, -1), WindDirection.W: (1, 0), WindDirection.NW: (1, 1)}


def field(terrain=Terrain.SPARSE_FOREST, weather=NORMAL, seed=0, shape=(SIZE, SIZE), **parameters) -> FireSimulation:
    simulation = FireSimulation(np.full(shape, terrain, dtype=np.uint8), seed=seed, fuel_types=FUEL_TYPES,
                                parameters=FireParameters(**parameters))
    simulation.set_weather(weather)
    return simulation


def reached(simulation) -> np.ndarray:
    return simulation.state != FireState.UNBURNED


def chance(weather=NORMAL, terrain=Terrain.SPARSE_FOREST, dx=1, dy=0) -> float:
    """Chance that one burning cell ignites the neighbour in the direction (dx, dy)."""
    simulation = field(terrain, weather)
    simulation.state[MIDDLE, MIDDLE] = FireState.BURNING
    return float(simulation.spread(simulation.state, simulation.parameters)[MIDDLE + dy, MIDDLE + dx])


# --- Weather ---------------------------------------------------------------------------------

def test_normal_weather_changes_nothing():
    assert NORMAL.ignition_factor == 1 and NORMAL.wind_factor(1, 0) == 1
    assert chance() == pytest.approx(FireParameters().spread_probability)


@pytest.mark.parametrize("wind", list(TOWARDS), ids=lambda wind: wind.name)
def test_chance_is_highest_with_the_wind_and_lowest_against_it(wind):
    dx, dy = TOWARDS[wind]
    weather = Weather(wind, 40)
    around = {(x, y): chance(weather, dx=x, dy=y) for x in (-1, 0, 1) for y in (-1, 0, 1) if (x, y) != (0, 0)}
    assert max(around, key=around.get) == (dx, dy) and min(around, key=around.get) == (-dx, -dy)
    assert around[-dx, -dy] < chance() < around[dx, dy]
    assert around[-dy, dx] == pytest.approx(chance()) == pytest.approx(around[dy, -dx])  # beside the wind
    stronger = Weather(wind, 60)
    assert chance(stronger, dx=dx, dy=dy) > around[dx, dy] and chance(stronger, dx=-dx, dy=-dy) < around[-dx, -dy]


@pytest.mark.parametrize("wind", list(TOWARDS), ids=lambda wind: wind.name)
def test_fire_moves_with_the_wind(wind):
    """Average over several fires: their centre is shifted to where the wind blows, and fire still spreads backwards."""
    dx, dy = TOWARDS[wind]
    along, across, backwards = [], [], 0
    for seed in range(12):
        simulation = field(weather=Weather(wind, 40), seed=seed)
        simulation.ignite(MIDDLE, MIDDLE)
        for _ in range(22):
            simulation.step()
        rows, cols = np.nonzero(reached(simulation))
        length = np.hypot(dx, dy)
        position = ((cols - MIDDLE) * dx + (rows - MIDDLE) * dy) / length
        along.append(position.mean())
        across.append((((cols - MIDDLE) * -dy + (rows - MIDDLE) * dx) / length).mean())
        backwards += np.count_nonzero(position < 0)
    # Without wind the average of 12 fires lies within about 0.1 cells of the ignition point.
    assert np.mean(along) > 1.0 and abs(np.mean(across)) < 0.5 and backwards > 0


def test_wind_changes_the_reach_of_the_fire():
    """Clearly further with the wind than against it, and against it less far than without wind."""
    def reach(speed):
        distances = []
        for seed in range(8):
            simulation = field(weather=Weather(WindDirection.W, speed), seed=seed, shape=(81, 81))
            simulation.ignite(40, 40)
            for _ in range(40):
                simulation.step()
            cols = np.nonzero(reached(simulation))[1]
            distances.append((cols.max() - 40, 40 - cols.min()))
        return np.mean(distances, axis=0)

    calm, storm = reach(0), reach(60)
    assert storm[0] > calm[0] and storm[1] < 0.8 * calm[1] and storm[0] > 1.4 * storm[1]


def test_calm_ignores_speed_and_direction():
    for calm in (Weather(WindDirection.CALM, 60), Weather(WindDirection.W, 0)):
        assert calm.is_calm
        assert all(chance(calm, dx=dx, dy=dy) == pytest.approx(chance()) for dx, dy in TOWARDS.values())


def test_heat_helps_and_humidity_hinders():
    warm = [chance(Weather(temperature=t)) for t in range(-10, 51, 10)]
    humid = [chance(Weather(humidity=h)) for h in range(0, 101, 10)]
    assert all(a < b for a, b in zip(warm, warm[1:])) and all(a > b for a, b in zip(humid, humid[1:]))


def test_heat_and_humidity_change_real_fires():
    def burned(weather):
        cells = 0
        for seed in range(8):
            simulation = field(weather=weather, seed=seed)
            simulation.ignite(MIDDLE, MIDDLE)
            for _ in range(20):
                simulation.step()
            cells += np.count_nonzero(reached(simulation))
        return cells

    normal = burned(NORMAL)
    assert burned(Weather(temperature=5)) < 0.8 * normal < normal < 0.9 * burned(Weather(temperature=40))
    assert burned(Weather(humidity=90)) < 0.6 * normal < normal < 0.9 * burned(Weather(humidity=10))


def test_probabilities_stay_bounded_in_the_most_extreme_weather():
    rng = np.random.default_rng(1)
    for temperature in (-10, 50):
        for humidity in (0, 100):
            for wind in WindDirection:
                simulation = field(Terrain.GRASS, Weather(wind, 60, temperature, humidity), spread_probability=1.0)
                simulation.state[rng.random(simulation.state.shape) < 0.5] = FireState.BURNING
                values = simulation.spread(simulation.state, simulation.parameters)
                assert values.min() >= 0 and values.max() <= 1 and np.isfinite(values).all()
                assert chance(simulation.weather, Terrain.GRASS) <= MAX_NEIGHBOUR_PROBABILITY


def test_fire_never_jumps_even_in_a_storm():
    """At most one cell per tick, and a new fire needs time before it can spread further."""
    simulation = field(Terrain.GRASS, Weather(WindDirection.W, 60, 50, 0), shape=(9, 80))
    simulation.ignite(5, 4)
    for _ in range(40):
        simulation.step()
        assert np.nonzero(reached(simulation))[1].max() <= 5 + simulation.tick / simulation.parameters.igniting_ticks


def test_weather_can_change_during_a_fire():
    fires = [field(seed=3) for _ in range(2)]
    for fire in fires:
        fire.ignite(MIDDLE, MIDDLE)
        for _ in range(10):
            fire.step()
    assert np.array_equal(fires[0].state, fires[1].state)
    fires[0].set_weather(WEATHER_PRESETS["Extreme"])
    for fire in fires:
        for _ in range(10):
            fire.step()
    assert np.count_nonzero(reached(fires[0])) > np.count_nonzero(reached(fires[1]))


@pytest.mark.parametrize("wrong", [{"wind_speed": 61}, {"wind_speed": -1}, {"temperature": 51}, {"humidity": 101}, {"humidity": 40.5},
                                   {"temperature": "20"}, {"wind": "W"}, {"humidity": True}])
def test_impossible_weather_is_refused(wrong):
    with pytest.raises(ValueError):
        Weather(**wrong)


def test_presets_are_complete_and_ordered_by_danger():
    assert list(WEATHER_PRESETS) == ["Normal", "Hot and dry", "Windy", "Humid", "Extreme"]
    assert all(preset_name(weather) == name for name, weather in WEATHER_PRESETS.items())
    assert preset_name(replace(NORMAL, humidity=41)) == "Custom"

    def burned(name):
        total = 0
        for seed in (8, 21, 42):
            world = generate_world(seed, MapConfig())
            simulation = FireSimulation.for_world(world, weather=WEATHER_PRESETS[name])
            row, col = np.argwhere(world.terrain == Terrain.DENSE_FOREST)[200]
            simulation.ignite(int(col), int(row))
            for _ in range(60):
                simulation.step()
            total += np.count_nonzero(simulation.state != simulation._start)
        return total

    result = {name: burned(name) for name in WEATHER_PRESETS}
    assert result["Humid"] < result["Normal"] < result["Windy"] < result["Extreme"]
    assert result["Normal"] < result["Hot and dry"] < result["Extreme"]


# --- Fuel -----------------------------------------------------------------------------------------

def test_vegetation_differs_in_amount_ignition_and_duration():
    assert set(FUEL_TYPES) == set(VEGETATION)
    grass, bush, sparse, dense = (FUEL_TYPES[t] for t in (Terrain.GRASS, Terrain.BUSH, Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST))
    assert 0 < grass.amount < bush.amount < sparse.amount < dense.amount == 1
    assert grass.ignition > bush.ignition > sparse.ignition > dense.ignition > 0
    assert grass.duration < bush.duration < sparse.duration < dense.duration
    assert chance(terrain=Terrain.GRASS) > chance(terrain=Terrain.DENSE_FOREST)


@pytest.mark.parametrize("terrain", VEGETATION, ids=lambda terrain: terrain.name)
def test_fuel_is_used_up_while_burning(terrain):
    simulation = field(terrain, spread_probability=0.0)
    start, ticks = FUEL_TYPES[terrain].amount, round(8 * FUEL_TYPES[terrain].duration)
    assert (simulation.fuel == np.float32(start)).all() and simulation.burning_ticks[0, 0] == ticks
    simulation.ignite(MIDDLE, MIDDLE)
    history = []
    while simulation.is_active:
        state = simulation.state_at(MIDDLE, MIDDLE)
        before = float(simulation.fuel[MIDDLE, MIDDLE])
        simulation.step()
        history.append((state, before, float(simulation.fuel[MIDDLE, MIDDLE])))
    assert [state for state, *_ in history] == [FireState.IGNITING] * 2 + [FireState.BURNING] * ticks + [FireState.SMOLDERING] * 4
    assert all(before == after for state, before, after in history if state == FireState.IGNITING)
    assert all(before > after for state, before, after in history if state != FireState.IGNITING)
    assert history[1 + ticks][2] == pytest.approx(SMOLDERING_SHARE * start, abs=1e-5)  # when the flames die
    assert simulation.fuel[MIDDLE, MIDDLE] == 0 and simulation.state_at(MIDDLE, MIDDLE) == FireState.BURNED
    others = np.ones(simulation.state.shape, dtype=bool)
    others[MIDDLE, MIDDLE] = False
    assert (simulation.fuel[others] == np.float32(start)).all()
    simulation.reset()
    assert (simulation.fuel == np.float32(start)).all()


def test_only_vegetation_has_fuel(world):
    simulation = FireSimulation.for_world(world)
    assert np.array_equal(simulation.fuel > 0, np.isin(world.terrain, VEGETATION))
    assert np.array_equal(simulation.combustible, simulation.fuel > 0)


@pytest.mark.parametrize("weather", WEATHER_PRESETS.values(), ids=WEATHER_PRESETS)
def test_same_seed_and_weather_give_the_same_fire(weather):
    world = generate_world(11, preset_config(Environment.DRY))
    records = []
    simulation = FireSimulation.for_world(world, weather=weather)
    row, col = np.argwhere(np.isin(world.terrain, VEGETATION))[700].tolist()
    for simulation in (simulation, simulation, FireSimulation.for_world(world, weather=weather)):
        simulation.reset()
        assert simulation.ignite(col, row) and simulation.weather is weather
        while simulation.is_active:
            simulation.step()
        records.append((simulation.tick, simulation.state.tobytes(), simulation.fuel.tobytes(), simulation.damage.heat.tobytes()))
        assert not np.isin(simulation.state[~np.isin(world.terrain, VEGETATION)], (FireState.BURNED,)).any()
    assert records[0] == records[1] == records[2]
