"""How likely each cell is to catch fire during the next tick.

A spread model is any function with the signature of `uniform_spread`: it receives
the grid of fire states and returns one probability (0..1) per cell. The engine does
not know how the numbers are made, so a later model can replace the present one.

    uniform_spread       every neighbour has the same chance
    EnvironmentalSpread  vegetation, temperature, humidity and wind change the chance
"""

from collections.abc import Callable

import numpy as np

from firemind.simulation.fire_state import FireParameters, FireState
from firemind.simulation.weather import Weather

SpreadModel = Callable[[np.ndarray, FireParameters], np.ndarray]

# However extreme the weather is, no single neighbour ignites a cell with certainty.
MAX_NEIGHBOUR_PROBABILITY = 0.9

# The Moore neighbourhood: all eight cells around a cell, as (row, column) offsets.
MOORE_NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1),
                    (0, -1),           (0, 1),
                    (1, -1),  (1, 0),  (1, 1))


def count_neighbours(mask: np.ndarray) -> np.ndarray:
    """For every cell: how many of its eight neighbours are True.

    A border of False cells is added around the map. Cells at the edge therefore
    have fewer real neighbours, and fire cannot wrap around to the opposite side.
    """
    rows, cols = mask.shape
    padded = np.zeros((rows + 2, cols + 2), dtype=np.int8)
    padded[1:-1, 1:-1] = mask
    count = np.zeros((rows, cols), dtype=np.int8)
    for down, right in MOORE_NEIGHBOURS:
        count += padded[1 + down:1 + down + rows, 1 + right:1 + right + cols]
    return count


def uniform_spread(state: np.ndarray, parameters: FireParameters) -> np.ndarray:
    """Every burning neighbour gets its own independent chance p to ignite the cell.

    The cell stays unburned only if all n neighbours fail: (1 - p)^n.
    So it catches fire with probability 1 - (1 - p)^n.
    """
    burning_neighbours = count_neighbours(state == FireState.BURNING)
    return 1 - (1 - parameters.spread_probability) ** burning_neighbours


class EnvironmentalSpread:
    """Each burning neighbour has its own chance, because the wind helps some directions and hinders others:

        p = spread_probability * vegetation * temperature and humidity * wind(direction), limited to 0..0.9

    As before, a cell stays unburned only if all neighbours fail: the product of all (1 - p).
    Fire still advances at most one cell per tick, no matter how strong the wind is.
    """

    def __init__(self, weather: Weather, ignition: np.ndarray):
        self.weather = weather
        self.ignition = ignition  # factor of the vegetation in every cell, see fuel.py

    def __call__(self, state: np.ndarray, parameters: FireParameters) -> np.ndarray:
        rows, cols = state.shape
        burning = np.zeros((rows + 2, cols + 2), dtype=bool)
        burning[1:-1, 1:-1] = state == FireState.BURNING
        basic = parameters.spread_probability * self.weather.ignition_factor * self.ignition
        stays_unburned = np.ones(state.shape)
        for down, right in MOORE_NEIGHBOURS:
            neighbour = burning[1 + down:1 + down + rows, 1 + right:1 + right + cols]
            # The neighbour lies in the direction (right, down), so its fire comes the opposite way.
            chance = np.clip(basic * self.weather.wind_factor(-right, -down), 0, MAX_NEIGHBOUR_PROBABILITY)
            stays_unburned *= 1 - chance * neighbour
        return 1 - stays_unburned
