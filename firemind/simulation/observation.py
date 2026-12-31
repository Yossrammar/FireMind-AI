"""The state of a simulation as numbers, for the coming Machine Learning phase. No model is used here.

`observe` describes ONE moment and only contains what is known at that moment. Everything that happens later
belongs to the targets of snapshots.py and is never part of an observation.
"""

import numpy as np

from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.simulation.spread import MOORE_NEIGHBOURS, count_neighbours
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import WorldMap

OUTSIDE = 255  # "fire state" of a neighbour beyond the border of the map
TREES_IN_CLOSED_FOREST = 4
LOW_VEGETATION = {Terrain.BUSH: 0.3, Terrain.GRASS: 0.1}  # density of cells without trees

# name -> meaning. Grids have the shape [rows, cols], neighbour_states has [8, rows, cols].
FEATURES = {
    "terrain": "Terrain number of the cell, see world/terrain.py",
    "vegetation_density": "0..1; trees in the cell / 4, bushes 0.3, grass 0.1, everything else 0",
    "fuel": "Fuel that is left, 0..1",
    "fire_state": "FireState number, see simulation/fire_state.py",
    "burning_neighbours": "Number of burning cells among the eight neighbours",
    "neighbour_states": "FireState of the neighbours in the order of MOORE_NEIGHBOURS; 255 = outside the map",
    "firebreak": "1 where a firebreak is",
    "building": "1 where a building is",
    "temperature": "Degrees Celsius, one number for the whole map",
    "humidity": "Percent, one number for the whole map",
    "wind_speed": "km/h, 0 when calm",
    "wind_x": "Movement of the air to the east in km/h",
    "wind_y": "Movement of the air to the south in km/h",
    "tick": "Number of ticks since the start",
}


def vegetation_density(world: WorldMap) -> np.ndarray:
    density = np.where(np.isin(world.terrain, FOREST_TYPES), world.tree_count / TREES_IN_CLOSED_FOREST, 0)
    for terrain, value in LOW_VEGETATION.items():
        density[world.terrain == terrain] = value
    return np.clip(density, 0, 1).astype(np.float32)


def neighbour_states(state: np.ndarray) -> np.ndarray:
    """[8, rows, cols]: the fire state of every neighbour of every cell."""
    rows, cols = state.shape
    padded = np.pad(state, 1, constant_values=OUTSIDE)
    return np.stack([padded[1 + down:1 + down + rows, 1 + right:1 + right + cols] for down, right in MOORE_NEIGHBOURS])


def observe(world: WorldMap, simulation: FireSimulation) -> dict[str, np.ndarray]:
    """All FEATURES of the present moment. The arrays are copies: later ticks do not change them."""
    state, weather = simulation.state, simulation.weather
    wind_x, wind_y = (0.0, 0.0) if weather.is_calm else weather.wind_vector
    return {
        "terrain": world.terrain.astype(np.uint8),
        "vegetation_density": vegetation_density(world),
        "fuel": simulation.fuel.copy(),
        "fire_state": state.copy(),
        "burning_neighbours": count_neighbours(state == FireState.BURNING).astype(np.uint8),
        "neighbour_states": neighbour_states(state),
        "firebreak": (world.terrain == Terrain.FIREBREAK).astype(np.uint8),
        "building": (world.terrain == Terrain.BUILDING).astype(np.uint8),
        "temperature": np.float32(weather.temperature),
        "humidity": np.float32(weather.humidity),
        "wind_speed": np.float32(0 if weather.is_calm else weather.wind_speed),
        "wind_x": np.float32(wind_x),
        "wind_y": np.float32(wind_y),
        "tick": np.int32(simulation.tick),
    }
