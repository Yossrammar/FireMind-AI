"""Application state. Contains no drawing code and does not import pygame."""

from firemind.world.generator import generate_world
from firemind.world.statistics import MapStatistics, compute_statistics
from firemind.world.world_map import WorldMap


class AppState:
    """Everything the interface shows: the map, its statistics and view options."""

    def __init__(self, world: WorldMap):
        self.show_grid = False
        self.set_world(world)

    def set_world(self, world: WorldMap) -> None:
        self.world = world
        self.statistics: MapStatistics = compute_statistics(world)
        self.selected: tuple[int, int] | None = None

    def reset_world(self) -> None:
        """Rebuild the current map from its original seed and settings."""
        self.set_world(generate_world(self.world.seed, self.world.config))

    def select(self, cell: tuple[int, int] | None) -> None:
        if cell is not None and not self.world.in_bounds(*cell):
            raise IndexError(f"cell {cell} is outside the map")
        self.selected = cell
