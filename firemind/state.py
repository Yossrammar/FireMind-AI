"""Application state. Contains no drawing code and does not import pygame."""

from firemind.simulation.engine import FireSimulation
from firemind.simulation.runner import SimulationRunner
from firemind.world.generator import generate_world
from firemind.world.statistics import MapStatistics, compute_statistics
from firemind.world.terrain import FOREST_TYPES
from firemind.world.world_map import WorldMap


class AppState:
    """Everything the interface shows: the map, its statistics, the fire and view options."""

    def __init__(self, world: WorldMap):
        self.show_grid = False
        self.set_world(world)

    def set_world(self, world: WorldMap) -> None:
        self.world = world
        self.statistics: MapStatistics = compute_statistics(world)
        self.selected: tuple[int, int] | None = None
        self.fire = SimulationRunner(FireSimulation.for_world(world))  # unburned and paused

    def reset_world(self) -> None:
        """Rebuild the current map from its original seed and settings."""
        self.set_world(generate_world(self.world.seed, self.world.config))

    def ignite(self, col: int, row: int) -> bool:
        """Start a fire by hand. Only forest can be chosen, although fire also spreads through grass."""
        return self.world.terrain_at(col, row) in FOREST_TYPES and self.fire.simulation.ignite(col, row)

    def select(self, cell: tuple[int, int] | None) -> None:
        if cell is not None and not self.world.in_bounds(*cell):
            raise IndexError(f"cell {cell} is outside the map")
        self.selected = cell
