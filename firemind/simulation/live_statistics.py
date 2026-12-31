"""Statistics of a running fire, always counted from the map and the simulation.

Trees belong to the state of their cell. At every moment each tree is counted exactly once:

    trees at the start = remaining + burning + burned + removed for firebreaks
"""

from dataclasses import dataclass

import numpy as np

from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import ACTIVE_STATES, FireState
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import WorldMap

MINUTES_PER_TICK = 1  # agreed scale for the simulated time; it is not a measured value
RATE_TICKS = 10       # the spread rate is the average over this many ticks


@dataclass(frozen=True)
class LiveStatistics:
    tick: int
    trees_at_start: int       # including those that were later removed for firebreaks
    trees_remaining: int
    trees_burning: int        # in cells that are igniting, burning or smoldering
    trees_burned: int
    trees_cleared: int
    burning_cells: int        # with open flames
    active_cells: int         # igniting, burning or smoldering
    burned_cells: int
    combustible_cells: int    # everything that could burn at the start
    forest_at_start: float    # share of the whole map
    forest_remaining: float
    buildings: int
    buildings_affected: int   # damaged or destroyed
    buildings_destroyed: int
    firebreak_cells: int
    spread_rate: float        # cells that caught fire per tick, average of the last RATE_TICKS ticks

    @property
    def burned_share(self) -> float:
        """Burned part of the combustible area, 0..1."""
        return self.burned_cells / self.combustible_cells if self.combustible_cells else 0.0

    @property
    def buildings_remaining(self) -> int:
        """Not destroyed; damaged buildings are still standing."""
        return self.buildings - self.buildings_destroyed

    @property
    def minutes(self) -> int:
        return self.tick * MINUTES_PER_TICK

    @property
    def elapsed_time(self) -> str:
        return f"{self.minutes // 60} h {self.minutes % 60:02d} min"


def live_statistics(world: WorldMap, simulation: FireSimulation) -> LiveStatistics:
    state, trees = simulation.state, world.tree_count
    active, burned = np.isin(state, ACTIVE_STATES), state == FireState.BURNED
    forest = np.isin(world.terrain, FOREST_TYPES)
    cleared_forest = [len(props) for terrain, props in world.cleared.values() if terrain in FOREST_TYPES]
    burning_trees, burned_trees = int(trees[active].sum()), int(trees[burned].sum())
    houses, recent = simulation.damage.count(), simulation.new_fires[-RATE_TICKS:]
    return LiveStatistics(
        tick=simulation.tick,
        trees_at_start=int(trees.sum()) + sum(cleared_forest),
        trees_remaining=int(trees.sum()) - burning_trees - burned_trees,
        trees_burning=burning_trees,
        trees_burned=burned_trees,
        trees_cleared=sum(cleared_forest),
        burning_cells=int(np.count_nonzero(state == FireState.BURNING)),
        active_cells=int(np.count_nonzero(active)),
        burned_cells=int(np.count_nonzero(burned)),
        combustible_cells=int(np.count_nonzero(simulation.combustible)),
        forest_at_start=(int(np.count_nonzero(forest)) + len(cleared_forest)) / state.size,
        forest_remaining=int(np.count_nonzero(forest & (state == FireState.UNBURNED))) / state.size,
        buildings=sum(houses.values()),
        buildings_affected=houses[HouseStatus.DAMAGED] + houses[HouseStatus.DESTROYED],
        buildings_destroyed=houses[HouseStatus.DESTROYED],
        firebreak_cells=int(np.count_nonzero(world.terrain == Terrain.FIREBREAK)),
        spread_rate=sum(recent) / len(recent) if recent else 0.0)
