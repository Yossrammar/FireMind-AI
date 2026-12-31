"""How much there is to burn: the difference between grass, bushes and forest."""

from dataclasses import dataclass

import numpy as np

from firemind.world.terrain import Terrain

SMOLDERING_SHARE = 0.15  # this part of the fuel is left when the flames die; it is used up while smoldering


@dataclass(frozen=True)
class FuelType:
    amount: float    # 0..1, compared with dense forest
    ignition: float  # how easily it catches fire: multiplies the spread probability
    duration: float  # how long it burns: multiplies FireParameters.burning_ticks


# Thin fuel catches fire easily and is gone quickly; thick wood resists longer, but burns for a long time.
FUEL_TYPES = {
    Terrain.GRASS: FuelType(amount=0.25, ignition=1.25, duration=0.5),
    Terrain.BUSH: FuelType(amount=0.50, ignition=1.10, duration=0.75),
    Terrain.SPARSE_FOREST: FuelType(amount=0.75, ignition=1.0, duration=1.0),
    Terrain.DENSE_FOREST: FuelType(amount=1.0, ignition=0.90, duration=1.5),
}
UNIFORM_FUEL = dict.fromkeys(FUEL_TYPES, FuelType(1.0, 1.0, 1.0))  # everything burns alike: for tests and comparisons


def fuel_grids(terrain: np.ndarray, types: dict[Terrain, FuelType], burning_ticks: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuel, ignition factor and number of burning ticks of every cell. Terrain without a fuel type has no fuel."""
    amount = np.zeros(terrain.shape, dtype=np.float32)
    ignition = np.zeros(terrain.shape, dtype=np.float32)
    ticks = np.ones(terrain.shape, dtype=np.int32)
    for kind, fuel in types.items():
        cells = terrain == kind
        amount[cells], ignition[cells] = fuel.amount, fuel.ignition
        ticks[cells] = max(1, round(fuel.duration * burning_ticks))
    return amount, ignition, ticks
