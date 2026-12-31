"""Fire states of a cell and the adjustable parameters of the simulation.

The terrain says what a cell IS (forest, water, road ...). Fire never changes it.
The fire state says what is HAPPENING there. Both are stored in separate grids.
"""

from dataclasses import dataclass
from enum import IntEnum

from firemind.world.terrain import Terrain


class FireState(IntEnum):
    UNBURNED = 0       # can catch fire
    IGNITING = 1       # has caught fire, but does not spread it yet
    BURNING = 2        # the only state that spreads fire
    SMOLDERING = 3     # still hot, no longer spreads fire
    BURNED = 4         # burned out for good
    CLEARED = 5        # firebreak: vegetation removed, cannot burn
    NON_FLAMMABLE = 6  # water, rock, road, bridge, building

    @property
    def label(self) -> str:
        return self.name.replace("_", "-").capitalize()


ACTIVE_STATES = (FireState.IGNITING, FireState.BURNING, FireState.SMOLDERING)

# Buildings are here because they are not vegetation: their damage is tracked in damage.py.
NON_FLAMMABLE_TERRAIN = (Terrain.WATER, Terrain.ROCK, Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING, Terrain.FIREBREAK)


@dataclass(frozen=True)
class FireParameters:
    spread_probability: float = 0.30  # chance per burning neighbour and tick
    igniting_ticks: int = 2
    burning_ticks: int = 8            # of sparse forest; fuel.py defines the other vegetation
    smoldering_ticks: int = 4
    ticks_per_second: float = 5.0
    house_strength: int = 24          # heat a house withstands; see damage.py

    def __post_init__(self):
        if not 0 <= self.spread_probability <= 1:
            raise ValueError("spread_probability must be between 0 and 1")
        if min(self.igniting_ticks, self.burning_ticks, self.smoldering_ticks, self.house_strength) < 1:
            raise ValueError("durations and house_strength must be at least 1")
        if not self.ticks_per_second > 0:
            raise ValueError("ticks_per_second must be positive")
