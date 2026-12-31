"""Application state. Contains no drawing code and does not import pygame."""

from collections.abc import Iterable

from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.simulation.firebreaks import build_firebreaks, remove_firebreaks
from firemind.simulation.live_statistics import LiveStatistics, live_statistics
from firemind.simulation.runner import SimulationRunner
from firemind.simulation.weather import NORMAL, Weather
from firemind.tools import TOOLS, MapTool
from firemind.world.generator import generate_world
from firemind.world.statistics import MapStatistics, compute_statistics
from firemind.world.terrain import FOREST_TYPES
from firemind.world.world_map import Cell, Content, WorldMap


class AppState:
    """Everything the interface shows: the map, its statistics, the fire, the weather, the active tool and view options."""

    def __init__(self, world: WorldMap):
        self.show_grid = False
        self.fire: SimulationRunner | None = None
        self.weather = NORMAL
        self._live: LiveStatistics | None = None
        self._live_key = None
        self.set_world(world)

    def set_world(self, world: WorldMap, unsaved: bool = False) -> None:
        """Show another map without fire. `unsaved`: it contains work of the user that is not in a file yet."""
        self.world = world
        self.unsaved = unsaved
        self.statistics: MapStatistics = compute_statistics(world)
        self.selected: tuple[int, int] | None = None
        self.tool: MapTool = TOOLS[0]  # a new or restored map starts with inspecting
        speed = self.fire.speed if self.fire else 1  # like the grid, the chosen speed stays for the next map
        self.fire = SimulationRunner(FireSimulation.for_world(world, weather=self.weather))  # unburned and paused
        self.fire.set_speed(speed)

    def reset_world(self) -> None:
        """Rebuild the current map from its original seed and settings."""
        self.set_world(generate_world(self.world.seed, self.world.config))

    def can_ignite(self, col: int, row: int) -> bool:
        """Only unburned forest can be chosen by hand, although fire also spreads through grass."""
        return (self.world.terrain_at(col, row) in FOREST_TYPES
                and self.fire.simulation.state_at(col, row) == FireState.UNBURNED)

    def ignite(self, col: int, row: int) -> bool:
        """Start a fire by hand."""
        return self.can_ignite(col, row) and self.fire.simulation.ignite(col, row)

    def set_weather(self, weather: Weather) -> None:
        """Also possible during a fire; the next tick already follows the new weather."""
        self.weather = weather
        self.fire.simulation.set_weather(weather)

    # --- Firebreaks made by hand -----------------------------------------------------------
    def build_firebreaks(self, cells: Iterable[Cell]) -> dict[Cell, Content]:
        """Returns the new content of the cells that have changed."""
        return self._change_map(*build_firebreaks(self.world, self.fire.simulation, cells))

    def remove_firebreaks(self, cells: Iterable[Cell]) -> dict[Cell, Content]:
        return self._change_map(*remove_firebreaks(self.world, self.fire.simulation, cells))

    def _change_map(self, world: WorldMap, changed: dict[Cell, Content]) -> dict[Cell, Content]:
        if changed:
            self.world, self.unsaved = world, True
            self.statistics = compute_statistics(world)
        return changed

    @property
    def live(self) -> LiveStatistics:
        """Statistics of the present tick; counted again only when something has changed."""
        key = self.world, self.fire.simulation, self.fire.simulation.version
        if self._live_key is None or any(a is not b for a, b in zip(key[:2], self._live_key)) or key[2] != self._live_key[2]:
            self._live, self._live_key = live_statistics(self.world, self.fire.simulation), key
        return self._live

    def select(self, cell: tuple[int, int] | None) -> None:
        if cell is not None and not self.world.in_bounds(*cell):
            raise IndexError(f"cell {cell} is outside the map")
        self.selected = cell
