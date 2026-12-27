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
from firemind.simulation.spread import SpreadModel, uniform_spread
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

    `state` and `ticks_in_state` are indexed [row, col], like the terrain.
    """

    def __init__(self, terrain: np.ndarray, houses: Sequence[House] = (),
                 villages: Sequence[tuple[float, float]] = (), seed: int = 0,
                 parameters: FireParameters = FireParameters(), spread: SpreadModel = uniform_spread):
        self.parameters = parameters
        self.spread = spread
        self.seed = seed
        self.damage = VillageDamage(houses, villages, parameters.house_strength)
        self._start = np.where(np.isin(terrain, NON_FLAMMABLE_TERRAIN),
                               FireState.NON_FLAMMABLE, FireState.UNBURNED).astype(np.uint8)
        # state -> (following state, number of ticks before the change)
        self._transitions = {
            FireState.IGNITING: (FireState.BURNING, parameters.igniting_ticks),
            FireState.BURNING: (FireState.SMOLDERING, parameters.burning_ticks),
            FireState.SMOLDERING: (FireState.BURNED, parameters.smoldering_ticks),
        }
        self.version = 0  # increases with every change, so the display knows when to repaint
        self.reset()

    @classmethod
    def for_world(cls, world: WorldMap, parameters: FireParameters = FireParameters()) -> "FireSimulation":
        """The map seed also drives the fire: same map and same ignitions, same fire."""
        return cls(world.terrain, world.houses, world.villages, world.seed, parameters)

    def reset(self) -> None:
        """Return to the unburned map. Restarting the random generator makes a replay identical."""
        self.tick = 0
        self.state = self._start.copy()
        self.ticks_in_state = np.zeros(self.state.shape, dtype=np.int32)
        self._next_state = np.empty_like(self.state)  # the second buffers
        self._next_ticks = np.empty_like(self.ticks_in_state)
        self._random = np.random.default_rng(self.seed)
        self.damage.reset()
        self.version += 1

    # --- Changes from outside, applied between two ticks ------------------------------
    def ignite(self, col: int, row: int) -> bool:
        """Set an unburned cell on fire. Returns False if the cell cannot burn."""
        return self._change_unburned(col, row, FireState.IGNITING)

    def clear(self, col: int, row: int) -> bool:
        """Remove the vegetation of an unburned cell, so that it cannot catch fire."""
        return self._change_unburned(col, row, FireState.CLEARED)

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

        # Cells on fire: move on when their time in the current state is over.
        for current, (following, duration) in self._transitions.items():
            new[(old == current) & (ticks >= duration)] = following

        ticks[new != old] = 0
        self.damage.add_heat(old == FireState.BURNING)

        self.state, self._next_state = new, old
        self.ticks_in_state, self._next_ticks = ticks, self.ticks_in_state
        self.tick += 1
        self.version += 1

    # --- Reading ------------------------------------------------------------------------------
    def state_at(self, col: int, row: int) -> FireState:
        rows, cols = self.state.shape
        if not (0 <= col < cols and 0 <= row < rows):  # numpy would accept negative indices
            raise IndexError(f"cell ({col}, {row}) is outside the map")
        return FireState(int(self.state[row, col]))

    @property
    def is_active(self) -> bool:
        return bool(np.isin(self.state, ACTIVE_STATES).any())

    def statistics(self) -> FireStatistics:
        counts = np.bincount(self.state.ravel(), minlength=len(FireState))
        return FireStatistics(self.tick, {state: int(counts[state]) for state in FireState}, self.damage.count())
