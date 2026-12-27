"""Village damage, tracked separately from the vegetation fire.

Houses are not cells of the automaton: they never burn as cells and never spread
fire. Instead each house collects heat. Every BURNING cell that touches the house
adds 1 per tick. A house with some heat is damaged; when the heat reaches
`house_strength`, it is destroyed. Damage never heals.
"""

from collections.abc import Sequence
from enum import IntEnum

import numpy as np

from firemind.world.world_map import House


class HouseStatus(IntEnum):
    INTACT = 0
    DAMAGED = 1
    DESTROYED = 2

    @property
    def label(self) -> str:
        return self.name.capitalize()


class VillageDamage:
    def __init__(self, houses: Sequence[House], villages: Sequence[tuple[float, float]], strength: int):
        self.houses = tuple(houses)
        self.strength = strength
        self.heat = np.zeros(len(self.houses), dtype=np.int32)
        # Each house belongs to the village with the nearest centre.
        self.village_of = [
            min(range(len(villages)), default=0, key=lambda i: (house.col + house.cols / 2 - villages[i][0]) ** 2
                + (house.row + house.rows / 2 - villages[i][1]) ** 2)
            for house in self.houses]

    def add_heat(self, burning: np.ndarray) -> None:
        """One tick. `burning` marks the BURNING cells of the previous grid."""
        for i, house in enumerate(self.houses):
            # The house plus a border of one cell; max() because numpy accepts negative indices.
            area = burning[max(0, house.row - 1):house.row + house.rows + 1,
                           max(0, house.col - 1):house.col + house.cols + 1]
            self.heat[i] = min(self.strength, self.heat[i] + np.count_nonzero(area))

    def status(self, index: int) -> HouseStatus:
        if self.heat[index] == 0:
            return HouseStatus.INTACT
        return HouseStatus.DESTROYED if self.heat[index] >= self.strength else HouseStatus.DAMAGED

    def status_at(self, col: int, row: int) -> HouseStatus | None:
        """Status of the house covering a cell, or None if there is no house."""
        for i, house in enumerate(self.houses):
            if house.col <= col < house.col + house.cols and house.row <= row < house.row + house.rows:
                return self.status(i)
        return None

    def count(self, village: int | None = None) -> dict[HouseStatus, int]:
        """Number of houses per status, for one village or for the whole map."""
        found = [self.status(i) for i in range(len(self.houses)) if village in (None, self.village_of[i])]
        return {status: found.count(status) for status in HouseStatus}

    def reset(self) -> None:
        self.heat[:] = 0
