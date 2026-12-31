"""The Cellular Automaton: a grid of cells that all change at the same moment.

One tick:
    1. Read only the current grid (what happened during the last tick).
    2. Write the result into a second grid (double buffering).
    3. Swap both grids.
Because no cell can see changes made during the same tick, the result does not
depend on the order of the cells and fire advances at most one cell per tick.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from firemind.simulation.damage import HouseStatus, VillageDamage
from firemind.simulation.fire_state import ACTIVE_STATES, NON_FLAMMABLE_TERRAIN, FireParameters, FireState
from firemind.simulation.fuel import FUEL_TYPES, SMOLDERING_SHARE, UNIFORM_FUEL, FuelType, fuel_grids
from firemind.simulation.spread import EnvironmentalSpread, SpreadModel, uniform_spread
from firemind.simulation.weather import NORMAL, Weather
from firemind.world.terrain import Terrain
from firemind.world.world_map import House, WorldMap


@dataclass(frozen=True)
class FireStatistics:
    tick: int
    cells: dict[FireState, int]
    houses: dict[HouseStatus, int]

    @property
    def active(self) -> int:
        return sum(self.cells[state] for state in ACTIVE_STATES)


class FireSimulation:
    """Fire on one map. The terrain is only read, never changed.

    All grids are indexed [row, col], like the terrain:
        state           FireState of every cell
        ticks_in_state  for how many ticks the cell has been in this state
        fuel            what is left to burn, 0..1; it is used up while a cell burns and smolders
        burning_ticks   how long the cell burns, which depends on its vegetation

    Without further arguments all vegetation burns alike and there is no weather. for_world() creates
    the complete model with different fuels and weather.
    """

    def __init__(self, terrain: np.ndarray, houses: Sequence[House] = (),
                 villages: Sequence[tuple[float, float]] = (), seed: int = 0,
                 parameters: FireParameters = FireParameters(), spread: SpreadModel = uniform_spread,
                 fuel_types: dict[Terrain, FuelType] = UNIFORM_FUEL):
        self.parameters = parameters
        self.spread = spread
        self.weather = NORMAL
        self.seed = seed
        self._fuel_types = fuel_types
        self.damage = VillageDamage(houses, villages, parameters.house_strength)
        self._read_terrain(terrain)
        # state -> (following state, number of ticks before the change)
        self._transitions = {
            FireState.IGNITING: (FireState.BURNING, parameters.igniting_ticks),
            FireState.BURNING: (FireState.SMOLDERING, self.burning_ticks),
            FireState.SMOLDERING: (FireState.BURNED, parameters.smoldering_ticks),
        }
        self.version = 0  # increases with every change, so the display knows when to repaint
        self.reset()

    @classmethod
    def for_world(cls, world: WorldMap, parameters: FireParameters = FireParameters(), weather: Weather = NORMAL
                  ) -> "FireSimulation":
        """The map seed also drives the fire: same map, weather and ignitions, same fire."""
        simulation = cls(world.terrain, world.houses, world.villages, world.seed, parameters, fuel_types=FUEL_TYPES)
        simulation.set_weather(weather)
        return simulation

    def _read_terrain(self, terrain: np.ndarray) -> None:
        """Derive the unburned map: which cells can burn, how easily, how long and with how much fuel."""
        self._start = np.where(np.isin(terrain, NON_FLAMMABLE_TERRAIN),
                               FireState.NON_FLAMMABLE, FireState.UNBURNED).astype(np.uint8)
        self._start[terrain == Terrain.FIREBREAK] = FireState.CLEARED
        self._start_fuel, self._ignition, self.burning_ticks = fuel_grids(
            terrain, self._fuel_types, self.parameters.burning_ticks)

    def reset(self) -> None:
        """Return to the unburned map. Restarting the random generator makes a replay identical."""
        self.tick = 0
        self.state = self._start.copy()
        self.ticks_in_state = np.zeros(self.state.shape, dtype=np.int32)
        self.fuel = self._start_fuel.copy()
        self.ignitions: list[tuple[int, int, int]] = []  # fires started from outside: (tick, col, row)
        self.new_fires: list[int] = []  # for every tick: how many cells the fire has reached
        self._next_state = np.empty_like(self.state)  # the second buffers
        self._next_ticks = np.empty_like(self.ticks_in_state)
        self._random = np.random.default_rng(self.seed)
        self.damage.reset()
        self.version += 1

    # --- Changes from outside, applied between two ticks ------------------------------
    def ignite(self, col: int, row: int) -> bool:
        """Set an unburned cell on fire. Returns False if the cell cannot burn."""
        done = self._change_unburned(col, row, FireState.IGNITING)
        if done:
            self.ignitions.append((self.tick, col, row))
        return done

    def clear(self, col: int, row: int) -> bool:
        """Remove the vegetation of an unburned cell until the next reset, so that it cannot catch fire.
        Permanent firebreaks belong to the map, see change_terrain()."""
        done = self._change_unburned(col, row, FireState.CLEARED)
        if done:
            self.fuel[row, col] = 0
        return done

    def change_terrain(self, terrain: np.ndarray) -> None:
        """Firebreaks were built or removed on the map. Cells that have burned or are burning stay as they are.

        Unlike clear(), this also counts after a reset.
        """
        self._read_terrain(terrain)
        self._transitions[FireState.BURNING] = FireState.SMOLDERING, self.burning_ticks
        if isinstance(self.spread, EnvironmentalSpread):
            self.set_weather(self.weather)
        untouched = np.isin(self.state, (FireState.UNBURNED, FireState.CLEARED)) & (self.state != self._start)
        self.state[untouched] = self._start[untouched]
        self.fuel[untouched] = self._start_fuel[untouched]
        self.ticks_in_state[untouched] = 0
        self.version += 1

    def set_weather(self, weather: Weather) -> None:
        """Takes effect with the next tick."""
        self.weather = weather
        self.spread = EnvironmentalSpread(weather, self._ignition)

    def _change_unburned(self, col: int, row: int, new: FireState) -> bool:
        if self.state_at(col, row) != FireState.UNBURNED:
            return False
        self.state[row, col] = new
        self.ticks_in_state[row, col] = 0
        self.version += 1
        return True

    # --- One tick -------------------------------------------------------------------------
    def step(self) -> None:
        old, new, ticks = self.state, self._next_state, self._next_ticks
        new[:] = old
        ticks[:] = self.ticks_in_state + 1

        # Unburned cells: compare one random number per cell with its probability. A number is
        # drawn for every cell, needed or not, so each cell always gets the same one on replay.
        probability = self.spread(old, self.parameters)
        catches_fire = (old == FireState.UNBURNED) & (self._random.random(old.shape) < probability)
        new[catches_fire] = FireState.IGNITING
        self.new_fires.append(int(np.count_nonzero(catches_fire)))

        # Cells on fire: move on when their time in the current state is over.
        for current, (following, duration) in self._transitions.items():
            new[(old == current) & (ticks >= duration)] = following

        ticks[new != old] = 0
        self._use_fuel(old, new)
        self.damage.add_heat(old == FireState.BURNING)

        self.state, self._next_state = new, old
        self.ticks_in_state, self._next_ticks = ticks, self.ticks_in_state
        self.tick += 1
        self.version += 1

    def _use_fuel(self, old: np.ndarray, new: np.ndarray) -> None:
        """Flames consume most of the fuel evenly over the burning time; smoldering uses up the rest."""
        burning, smoldering = old == FireState.BURNING, old == FireState.SMOLDERING
        self.fuel[burning] -= ((1 - SMOLDERING_SHARE) * self._start_fuel / self.burning_ticks)[burning]
        self.fuel[smoldering] -= (SMOLDERING_SHARE * self._start_fuel / self.parameters.smoldering_ticks)[smoldering]
        np.maximum(self.fuel, 0, out=self.fuel)
        self.fuel[new == FireState.BURNED] = 0

    # --- Reading ------------------------------------------------------------------------------
    def state_at(self, col: int, row: int) -> FireState:
        rows, cols = self.state.shape
        if not (0 <= col < cols and 0 <= row < rows):  # numpy would accept negative indices
            raise IndexError(f"cell ({col}, {row}) is outside the map")
        return FireState(int(self.state[row, col]))

    @property
    def combustible(self) -> np.ndarray:
        """[row, col] -> True where there was something to burn before the fire."""
        return self._start == FireState.UNBURNED

    @property
    def is_active(self) -> bool:
        return bool(np.isin(self.state, ACTIVE_STATES).any())

    def statistics(self) -> FireStatistics:
        counts = np.bincount(self.state.ravel(), minlength=len(FireState))
        return FireStatistics(self.tick, {state: int(counts[state]) for state in FireState}, self.damage.count())
