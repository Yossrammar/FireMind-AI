"""Vegetation and rocks for single cells that are painted in the map editor. Does not import pygame.

The number, species and size of the plants follow exactly the rules of the generator. In addition the
plants keep away from roads, water and houses, because the generator never plants trees that close to them.
The result depends only on the map seed, the cell and the terrain, not on when or how often it is painted.
"""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from firemind.world.environment import PRESETS
from firemind.world.generator import create_cell_props
from firemind.world.terrain import FOREST_TYPES, VEGETATION, Terrain
from firemind.world.world_map import BUSH_RADIUS, ROCK_RADIUS, TREE_RADIUS, Path, Prop, WorldMap, distance_field, union_distance

PAINTABLE = (*VEGETATION, Terrain.WATER, Terrain.ROCK, Terrain.FIREBREAK)  # everything else is protected
OTHER_PLACES = 30        # places tried for a plant that has no room
OVERHANG = 0.12          # so many cells of a crown may reach over an edge
RIVER_BANK = 0.15        # plants stay this far away from the water
HOUSES_NEAR = 4          # cells; houses farther away do not matter for a plant
OPEN_DISTANCE = 1.6      # from the centre of a cell: farther away nothing can be in the way of its plants


def find_open_land(world: WorldMap) -> np.ndarray:
    """[row, col] -> True where plants surely have room, so that create_plants() can skip the slow check."""
    result = np.ones(world.terrain.shape, dtype=bool)
    for paths in (world.roads, world.rivers):
        result &= distance_field(paths, world.cols, world.rows, 1) < -OPEN_DISTANCE
    for house in world.houses:
        result[max(0, house.row - 2):house.row + house.rows + 2, max(0, house.col - 2):house.col + house.cols + 2] = False
    return result


def create_plants(world: WorldMap, col: int, row: int, terrain: Terrain, is_open: bool = False) -> tuple[Prop, ...]:
    """The trees, bushes or rocks of a newly painted cell (nothing for grassland and water).
    `is_open` comes from find_open_land()."""
    rng = np.random.default_rng((world.seed, 7, col, row, terrain))
    growth = PRESETS[world.config.environment].growth
    plants = create_cell_props(terrain, col, row, world.conifer_chance[row, col], growth, rng)
    if is_open:
        return tuple(plants)
    return _arrange(world, plants, terrain, rng)


def make_room(world: WorldMap, col: int, row: int, terrain: Terrain, plants: tuple[Prop, ...]) -> tuple[Prop, ...]:
    """The same plants, but moved or smaller where they would cover a newly built house."""
    return _arrange(world, plants, terrain, np.random.default_rng((world.seed, 8, col, row, terrain)))


def _arrange(world: WorldMap, plants: Iterable[Prop], terrain: Terrain, rng: np.random.Generator) -> tuple[Prop, ...]:
    radius = TREE_RADIUS if terrain in FOREST_TYPES else BUSH_RADIUS if terrain == Terrain.BUSH else ROCK_RADIUS
    placed: list[Prop] = []
    for plant in plants:
        placed.append(_with_room(world, plant, radius, placed, rng))
    return tuple(placed)


def _rivers_near(world: WorldMap, col: int, row: int) -> tuple[Path, ...]:
    """The rivers a plant has to avoid: none if the cell itself is a part of a river that has been filled up."""
    return () if union_distance(world.rivers, [col + 0.5], [row + 0.5])[0] > 0 else world.rivers


def _room(world: WorldMap, rivers: tuple[Path, ...], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from each position (all in one cell) to the nearest road, river bank or house, in cells."""
    room = np.minimum(-union_distance(world.roads, x, y), -union_distance(rivers, x, y) - RIVER_BANK)
    for house in world.houses:
        if not (house.col - HOUSES_NEAR < x[0] < house.col + house.cols + HOUSES_NEAR
                and house.row - HOUSES_NEAR < y[0] < house.row + house.rows + HOUSES_NEAR):
            continue  # too far away to be in the way of a plant
        dx = np.maximum(np.maximum(house.col - x, x - house.col - house.cols), 0)
        dy = np.maximum(np.maximum(house.row - y, y - house.row - house.rows), 0)
        room = np.minimum(room, np.hypot(dx, dy))
    return room


def _with_room(world: WorldMap, plant: Prop, radius: tuple[float, ...], others: list[Prop], rng: np.random.Generator) -> Prop:
    """The plant itself or, if it would cover a road, water or a house, a version of it at a better place."""
    col, row = int(plant.x), int(plant.y)
    rivers = _rivers_near(world, col, row)
    if _room(world, rivers, np.array([plant.x]), np.array([plant.y]))[0] >= radius[plant.size] - OVERHANG:
        return plant
    x, y = col + rng.uniform(0.05, 0.95, OTHER_PLACES), row + rng.uniform(0.05, 0.95, OTHER_PLACES)
    room = _room(world, rivers, x, y)
    for size in range(plant.size, -1, -1):  # rather a smaller plant than one in the wrong place
        fits = np.flatnonzero(room >= radius[size] - OVERHANG)
        if len(fits):
            gaps = [min((np.hypot(x[i] - o.x, y[i] - o.y) for o in others), default=0.0) for i in fits]
            best = fits[int(np.argmax(gaps))]  # far away from the other plants of this cell
            return replace(plant, x=float(x[best]), y=float(y[best]), size=size)
    best = int(np.argmax(room))  # a very narrow strip of land: as far away as possible
    return replace(plant, x=float(x[best]), y=float(y[best]), size=0)
