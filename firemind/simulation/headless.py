"""Run simulations without a window, by program or from the command line. Never imports pygame.

    fire = HeadlessSimulation.create(seed=42, weather=WEATHER_PRESETS["Windy"])
    fire.ignite(20, 30)
    fire.advance(50)
    numbers = fire.observe()          # NumPy arrays, see observation.py
    print(fire.statistics())
    fire.reset()                      # the same ignitions now lead to the same fire again

From the command line, for example with a file of snapshots:

    python -m firemind.simulation.headless --seed 42 --ticks 60 --horizon 5 --output snapshots.npz
"""

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireParameters, FireState
from firemind.simulation.firebreaks import build_firebreaks, remove_firebreaks
from firemind.simulation.live_statistics import LiveStatistics, live_statistics
from firemind.simulation.observation import observe
from firemind.simulation.weather import NORMAL, WEATHER_PRESETS, Weather
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig
from firemind.world.world_map import Cell, WorldMap


class HeadlessSimulation:
    """A map together with its fire. The application uses the same engine, so both give the same results."""

    def __init__(self, world: WorldMap, weather: Weather = NORMAL, parameters: FireParameters = FireParameters()):
        self.world = world
        self.fire = FireSimulation.for_world(world, parameters, weather)

    @classmethod
    def create(cls, seed: int, config: MapConfig = MapConfig(), weather: Weather = NORMAL,
               parameters: FireParameters = FireParameters()) -> "HeadlessSimulation":
        """Generate the map of this seed. For a saved scenario use load_scenario() and pass its map and weather."""
        return cls(generate_world(seed, config), weather, parameters)

    # --- Control -----------------------------------------------------------------
    def reset(self) -> None:
        """Tick 0 without fire. Map, firebreaks and weather stay."""
        self.fire.reset()

    def ignite(self, col: int, row: int) -> bool:
        """Set a cell on fire. False if nothing can burn there."""
        return self.fire.ignite(col, row)

    def ignite_random(self, count: int, seed: int) -> list[Cell]:
        """Set some randomly chosen cells on fire; the same seed chooses the same cells."""
        burnable = np.argwhere(self.fire.state == FireState.UNBURNED)
        chosen = np.random.default_rng(seed).permutation(len(burnable))[:count]
        cells = [(int(col), int(row)) for row, col in burnable[chosen]]
        for cell in cells:
            self.ignite(*cell)
        return cells

    def set_weather(self, weather: Weather) -> None:
        self.fire.set_weather(weather)

    def build_firebreaks(self, cells: Iterable[Cell]) -> int:
        """Returns the number of cells that were cleared."""
        self.world, changed = build_firebreaks(self.world, self.fire, cells)
        return len(changed)

    def remove_firebreaks(self, cells: Iterable[Cell]) -> int:
        self.world, changed = remove_firebreaks(self.world, self.fire, cells)
        return len(changed)

    def advance(self, ticks: int = 1) -> int:
        """Simulate some ticks, but stop when the fire is out. Returns the number of simulated ticks."""
        for done in range(ticks):
            if not self.fire.is_active:
                return done
            self.fire.step()
        return ticks

    def run(self, most_ticks: int = 10_000) -> LiveStatistics:
        """Simulate until the fire is out and return the result."""
        self.advance(most_ticks)
        return self.statistics()

    # --- Reading -------------------------------------------------------------------
    @property
    def tick(self) -> int:
        return self.fire.tick

    @property
    def is_active(self) -> bool:
        return self.fire.is_active

    def observe(self) -> dict[str, np.ndarray]:
        return observe(self.world, self.fire)

    def statistics(self) -> LiveStatistics:
        return live_statistics(self.world, self.fire)


def main(arguments: list[str] | None = None) -> None:
    from firemind.simulation.snapshots import record_snapshots, save_snapshots

    parser = argparse.ArgumentParser(description="Simulate a fire without a window")
    parser.add_argument("--seed", type=int, default=42, help="seed of the map and the fire")
    parser.add_argument("--weather", choices=list(WEATHER_PRESETS), default="Normal")
    parser.add_argument("--fires", type=int, default=1, help="number of randomly chosen ignition points")
    parser.add_argument("--ticks", type=int, default=10_000, help="longest duration")
    parser.add_argument("--horizon", type=int, default=5, help="how many ticks the targets lie in the future")
    parser.add_argument("--interval", type=int, default=5, help="ticks between two snapshots")
    parser.add_argument("--output", type=Path, help="write snapshots to this .npz file")
    options = parser.parse_args(arguments)

    simulation = HeadlessSimulation.create(options.seed, weather=WEATHER_PRESETS[options.weather])
    print("Ignition points (column, row):", simulation.ignite_random(options.fires, options.seed))
    if options.output:
        snapshots = record_snapshots(simulation, options.ticks, options.horizon, options.interval)
        save_snapshots(options.output, snapshots)
        print(f"{len(snapshots)} snapshots written to {options.output}")
    else:
        simulation.advance(options.ticks)
    result = simulation.statistics()
    print(f"Tick {result.tick}: {result.burned_share:.1%} of the combustible area burned, "
          f"{result.trees_remaining} of {result.trees_at_start} trees left, "
          f"{result.buildings_affected} of {result.buildings} buildings affected")


if __name__ == "__main__":
    main()
