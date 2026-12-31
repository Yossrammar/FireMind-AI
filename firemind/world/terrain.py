"""Terrain types stored in the logical grid."""

from dataclasses import dataclass
from enum import IntEnum


class Terrain(IntEnum):
    GRASS = 0
    BUSH = 1
    SPARSE_FOREST = 2
    DENSE_FOREST = 3
    WATER = 4
    ROCK = 5
    ROAD = 6
    BRIDGE = 7
    BUILDING = 8
    FIREBREAK = 9


@dataclass(frozen=True)
class TerrainInfo:
    label: str
    description: str
    color: tuple[int, int, int]  # used by the statistics bar


TERRAIN_INFO = {
    Terrain.DENSE_FOREST: TerrainInfo(
        "Dense forest", "Closed canopy with three or four trees per cell.", (46, 112, 62)),
    Terrain.SPARSE_FOREST: TerrainInfo(
        "Sparse forest", "Open woodland with one or two trees per cell.", (94, 156, 82)),
    Terrain.BUSH: TerrainInfo(
        "Bushes", "Low shrubs growing between grass and forest.", (138, 176, 84)),
    Terrain.GRASS: TerrainInfo(
        "Grassland", "Open meadow without trees.", (176, 194, 112)),
    Terrain.WATER: TerrainInfo(
        "Water", "River with shallow, sandy banks.", (62, 146, 184)),
    Terrain.ROCK: TerrainInfo(
        "Rocks", "Stone outcrop on bare ground.", (150, 154, 154)),
    Terrain.ROAD: TerrainInfo(
        "Road", "Paved two-lane road.", (98, 106, 114)),
    Terrain.BRIDGE: TerrainInfo(
        "Bridge", "Road section crossing the river.", (190, 176, 150)),
    Terrain.BUILDING: TerrainInfo(
        "Building", "Part of a village house.", (206, 108, 78)),
    Terrain.FIREBREAK: TerrainInfo(
        "Firebreak", "Cleared strip of bare earth. Fire cannot cross it.", (156, 124, 88)),
}

FOREST_TYPES = (Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST)
VEGETATION = (Terrain.DENSE_FOREST, Terrain.SPARSE_FOREST, Terrain.BUSH, Terrain.GRASS)  # everything that can burn
ROAD_TYPES = (Terrain.ROAD, Terrain.BRIDGE)
