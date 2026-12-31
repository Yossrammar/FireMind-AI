"""Running and recording simulations without a window: the interface for the coming Machine Learning phase."""

import json
import subprocess
import sys

import numpy as np
import pytest

from firemind.simulation.fire_state import FireState
from firemind.simulation.headless import HeadlessSimulation, main
from firemind.simulation.observation import FEATURES, OUTSIDE
from firemind.simulation.snapshots import TARGETS, create_targets, load_snapshots, record_snapshots, save_snapshots
from firemind.simulation.spread import MOORE_NEIGHBOURS
from firemind.simulation.weather import WEATHER_PRESETS, Weather, WindDirection
from firemind.state import AppState
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.terrain import Terrain

SMALL = MapConfig(size=MapSize.SMALL)


@pytest.fixture
def fire() -> HeadlessSimulation:
    simulation = HeadlessSimulation.create(8, SMALL, WEATHER_PRESETS["Windy"])
    simulation.ignite_random(3, seed=5)
    return simulation


def same(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(np.array_equal(first[name], second[name]) for name in first)


def test_nothing_needs_pygame_or_a_window():
    code = ("import sys, firemind.simulation.headless, firemind.simulation.snapshots, firemind.world.scenario, "
            "firemind.simulation.firebreaks, firemind.simulation.live_statistics; "
            "from firemind.simulation.headless import main; main(['--seed', '3', '--ticks', '20']); "
            "sys.exit('pygame' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def test_control_and_reproduction(fire):
    assert fire.tick == 0 and fire.is_active and fire.advance(30) == 30 == fire.tick
    after_30 = fire.observe()
    result = fire.run()
    assert not fire.is_active and result.tick == fire.tick > 30 and fire.advance(10) == 0  # nothing left to simulate
    again = HeadlessSimulation.create(8, SMALL, WEATHER_PRESETS["Windy"])
    cells = again.ignite_random(3, seed=5)
    again.advance(30)
    assert same(again.observe(), after_30) and again.run() == result
    fire.reset()
    assert fire.tick == 0 and not fire.is_active and fire.statistics().burned_cells == 0
    assert all(fire.ignite(*cell) for cell in cells) and fire.run() == result
    assert not fire.ignite(*cells[0])


def test_the_application_gives_the_same_fire(fire):
    state = AppState(fire.world)
    state.set_weather(WEATHER_PRESETS["Windy"])
    for _, col, row in fire.fire.ignitions:
        state.fire.simulation.ignite(col, row)
    fire.advance(40)
    for _ in range(40):
        state.fire.step_once()
    assert np.array_equal(state.fire.simulation.state, fire.fire.state) and state.live == fire.statistics()


def test_firebreaks_and_weather(fire):
    row, col = np.argwhere(fire.fire.state == FireState.UNBURNED)[40].tolist()
    assert fire.build_firebreaks([(col, row)]) == 1 and fire.observe()["firebreak"].sum() == 1
    fire.set_weather(Weather(WindDirection.S, 30, 31, 22))
    seen = fire.observe()
    assert [float(seen[n]) for n in ("wind_speed", "temperature", "humidity", "wind_x", "wind_y")] == [30, 31, 22, 0, -30]
    assert fire.remove_firebreaks([(col, row)]) == 0  # not during a fire
    fire.reset()
    assert fire.remove_firebreaks([(col, row)]) == 1


def test_observations_describe_the_present_moment(fire):
    fire.build_firebreaks([(col, 15) for col in range(40)])
    fire.advance(12)
    seen, world, state = fire.observe(), fire.world, fire.fire.state
    assert seen.keys() == FEATURES.keys() and all(isinstance(value, (np.ndarray, np.generic)) for value in seen.values())
    assert np.array_equal(seen["terrain"], world.terrain) and np.array_equal(seen["fire_state"], state)
    assert np.array_equal(seen["building"] == 1, world.terrain == Terrain.BUILDING)
    assert np.array_equal(seen["firebreak"] == 1, world.terrain == Terrain.FIREBREAK) and seen["firebreak"].any()
    assert np.array_equal(seen["fuel"], fire.fire.fuel) and seen["tick"] == 12
    density = seen["vegetation_density"]
    assert density.min() == 0 and density.max() == 1 and (density[world.terrain == Terrain.WATER] == 0).all()
    rows, cols = state.shape
    for row, col in ((0, 0), (rows - 1, cols - 1), (3, 0), *np.argwhere(state == FireState.IGNITING)[:20].tolist()):
        around = [int(state[row + r, col + c]) if 0 <= row + r < rows and 0 <= col + c < cols else OUTSIDE
                  for r, c in MOORE_NEIGHBOURS]
        assert seen["neighbour_states"][:, row, col].tolist() == around
        assert seen["burning_neighbours"][row, col] == around.count(FireState.BURNING)
    copy = {name: np.array(value) for name, value in seen.items()}
    fire.advance(5)
    assert same(seen, copy)  # an observation never changes afterwards


@pytest.mark.parametrize("horizon, interval", [(1, 1), (5, 5), (4, 3), (3, 7)])
def test_snapshots_pair_now_with_the_real_future(fire, horizon, interval):
    snapshots = record_snapshots(fire, 30, horizon, interval)
    assert [int(s.inputs["tick"]) for s in snapshots] == list(range(0, 31 - horizon, interval))
    reference = HeadlessSimulation.create(8, SMALL, WEATHER_PRESETS["Windy"])
    reference.ignite_random(3, seed=5)
    moments = [reference.observe()]
    for _ in range(30):
        reference.advance()
        moments.append(reference.observe())
    for snapshot in snapshots:
        tick = int(snapshot.inputs["tick"])
        assert same(snapshot.inputs, moments[tick])  # recording has not influenced the fire
        assert np.array_equal(snapshot.targets["fire_state"], moments[tick + horizon]["fire_state"])


def test_inputs_and_targets_are_separate(fire):
    snapshots = record_snapshots(fire, 25, 5, 5)
    for snapshot in snapshots:
        assert snapshot.inputs.keys() == FEATURES.keys() and snapshot.targets.keys() == TARGETS.keys()
        assert not any(np.shares_memory(a, b) for a in snapshot.inputs.values() for b in snapshot.targets.values())
        now, later = snapshot.inputs["fire_state"], snapshot.targets["fire_state"]
        ignited = snapshot.targets["ignited"] == 1
        assert np.array_equal(ignited, (now == FireState.UNBURNED) & (later != FireState.UNBURNED)) and ignited.any()
    # Changing the future does not change any input.
    changed = create_targets(snapshots[0].inputs["fire_state"], np.zeros_like(now))
    assert not changed["ignited"].any() and same(snapshots[0].inputs, record_again(fire).inputs)
    assert "seed" not in FEATURES and snapshots[0].metadata["seed"] == 8


def record_again(fire):
    ignitions = list(fire.fire.ignitions)
    fire.reset()
    for _, col, row in ignitions:
        fire.ignite(col, row)
    return record_snapshots(fire, 25, 5, 5)[0]


def test_recording_ends_with_the_fire(fire):
    snapshots = record_snapshots(fire, 5000, 5, 10)
    assert not fire.is_active and fire.tick < 5000
    last = snapshots[-1]
    assert np.isin(last.inputs["fire_state"], (FireState.IGNITING, FireState.BURNING, FireState.SMOLDERING)).any()
    with pytest.raises(ValueError):
        record_snapshots(fire, 10, 0)


def test_files_contain_exactly_the_snapshots(fire, tmp_path):
    snapshots, path = record_snapshots(fire, 25, 5, 5), tmp_path / "new" / "fire.npz"
    save_snapshots(path, snapshots)
    loaded = load_snapshots(path)
    assert len(loaded) == len(snapshots)
    for a, b in zip(snapshots, loaded):
        assert same(a.inputs, b.inputs) and same(a.targets, b.targets)
        assert json.loads(json.dumps(a.metadata)) == b.metadata
        assert all(a.inputs[name].dtype == b.inputs[name].dtype for name in a.inputs)
    with np.load(path, allow_pickle=False) as file:
        assert set(file.files) == {"metadata"} | {f"input_{n}" for n in FEATURES} | {f"target_{n}" for n in TARGETS}
    with pytest.raises(ValueError):
        save_snapshots(tmp_path / "empty.npz", [])
    np.savez(tmp_path / "other.npz", metadata=np.array("{}"))
    with pytest.raises(ValueError):
        load_snapshots(tmp_path / "other.npz")


def test_command_line(tmp_path, capsys):
    path = tmp_path / "fire.npz"
    main(["--seed", "8", "--weather", "Extreme", "--fires", "2", "--ticks", "20", "--output", str(path)])
    text = capsys.readouterr().out
    assert "Tick 20" in text and "snapshots written" in text and load_snapshots(path)[0].metadata["weather"]["temperature"] == 45
