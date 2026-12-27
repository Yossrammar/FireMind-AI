"""Paints the ground (grass, forest floor, river, road, footpaths) with numpy.

Every surface type is a smooth mask between 0 and 1 computed from distances and
noise, never from square cells. That is why no tile borders are visible.
"""

from collections.abc import Generator

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX
from firemind.rendering.palettes import PALETTES
from firemind.utils.noise import fractal_noise, smoothstep, upsample
from firemind.world.terrain import Terrain
from firemind.world.world_map import WorldMap, distance_field

COARSE = 4  # samples per cell for distance fields, which are smooth and cheap to enlarge

# Water, sand and roads look the same in every environment; the rest comes from the palette.
SAND = (206, 188, 140)
WET_SAND = (138, 120, 84)
WATER_SHALLOW = (110, 178, 172)
WATER_MIDDLE = (56, 136, 160)
WATER_DEEP = (32, 96, 134)
ASPHALT = (92, 95, 99)
ROAD_LINE = (222, 222, 212)


def _blend(image: np.ndarray, color, amount: np.ndarray) -> None:
    """Mix a colour into the image in place; `amount` is a 0..1 mask."""
    for channel in range(3):
        image[..., channel] += (color[channel] - image[..., channel]) * amount


def _footpath_distance(world: WorldMap, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance to the footpaths that link every front door with the nearest road,
    or with the village square when there is no road nearby."""
    distance = np.full(x.shape, 99.0, dtype=np.float32)
    roads = np.concatenate([road.points for road in world.roads]) if world.roads else np.empty((0, 2))
    for house in world.houses:
        ax, ay = house.door
        gaps = np.hypot(roads[:, 0] - ax, roads[:, 1] - ay)
        if len(gaps) and gaps.min() < 12:
            bx, by = roads[gaps.argmin()]
        else:
            bx, by = min(world.villages, key=lambda centre: np.hypot(centre[0] - ax, centre[1] - ay))
            np.minimum(distance, np.maximum(0, np.hypot(x - bx, y - by) - 0.9), out=distance)  # the square
        length2 = max((bx - ax) ** 2 + (by - ay) ** 2, 1e-6)
        # Project each sample onto the segment door -> target.
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length2, 0, 1)
        np.minimum(distance, np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)), out=distance)
    return distance


def paint_ground(world: WorldMap, fields: dict[str, np.ndarray] | None = None
                 ) -> Generator[tuple[float, str], None, pygame.Surface]:
    """Generator: yields (progress, description) between steps and returns the image.

    `fields` receives the noise and distance fields, so that burned_ground.py can paint the same land.
    """
    rng = np.random.default_rng((world.seed, 1))  # separate stream: does not affect the map
    palette = PALETTES[world.config.environment]
    cell = GROUND_CELL_PX
    height, width = world.rows * cell, world.cols * cell

    def noise(cells: float, octaves: int) -> np.ndarray:
        return fractal_noise(height, width, cells * cell, octaves, rng)

    def mask(*types: Terrain) -> np.ndarray:
        return upsample(np.isin(world.terrain, types), height, width)

    y, x = (np.mgrid[0:world.rows * COARSE, 0:world.cols * COARSE].astype(np.float32) + 0.5) / COARSE
    large, medium, fine, grain = noise(palette.patch_size, 3), noise(1.6, 3), noise(0.35, 2), noise(0.07, 1)
    wobble = (medium - 0.5) * 0.45 + (fine - 0.5) * 0.12  # makes all borders irregular

    yield 0.12, "Painting meadows"
    # Grass: large meadows of different greens with dry patches.
    image = np.empty((height, width, 3), dtype=np.float32)
    image[:] = palette.grass_dark
    _blend(image, palette.grass_light, smoothstep(0.25, 0.75, large * 0.7 + medium * 0.3))
    _blend(image, palette.grass_dry, palette.dry_amount * smoothstep(0.6, 0.9, medium * 0.6 + (1 - large) * 0.45))

    if palette.bare_amount:  # soil or stone between the grass
        _blend(image, palette.bare, palette.bare_amount * smoothstep(0.52, 0.72, medium * 0.65 + fine * 0.35))

    yield 0.18, "Painting forest floor"
    # Forest floor: darker below the trees, with patches of fallen leaves.
    forest = mask(Terrain.DENSE_FOREST) + 0.55 * mask(Terrain.SPARSE_FOREST)
    _blend(image, palette.forest_floor, 0.9 * smoothstep(0.15, 0.8, forest + wobble * 0.6))
    _blend(image, palette.leaf_litter, 0.45 * smoothstep(0.4, 0.9, forest) * smoothstep(0.5, 0.75, fine))
    _blend(image, palette.gravel, 0.75 * smoothstep(0.22, 0.75, mask(Terrain.ROCK) + wobble * 1.3))

    yield 0.24, "Shaping the relief"
    # Gentle relief: slopes of an invisible height map that face the light are brighter.
    slope_y, slope_x = np.gradient(noise(6, 3))
    relief = -(slope_x + slope_y) * cell
    image *= (1 + np.clip(relief * 0.55, -0.12, 0.12) 
              + (fine - 0.5) * (0.14 * palette.roughness) + (grain - 0.5) * (0.12 * palette.roughness))[..., None]

    yield 0.28, "Laying footpaths"
    # Village: worn ground near the houses and footpaths to the road.
    _blend(image, palette.dirt, 0.55 * smoothstep(0.3, 0.8, mask(Terrain.BUILDING) + wobble * 0.5))
    paths = upsample(_footpath_distance(world, x, y), height, width) + wobble * 0.45
    _blend(image, palette.dirt, 0.9 * smoothstep(0.30, 0.15, paths))

    yield 0.34, "Paving roads"
    # Road: gravel shoulder, asphalt with worn tracks, and edge lines.
    road = upsample(distance_field(world.roads, world.cols, world.rows, COARSE), height, width)
    _blend(image, palette.gravel, 0.85 * smoothstep(-0.34, -0.06, road + wobble * 0.5))
    _blend(image, ASPHALT, smoothstep(-0.03, 0.03, road))
    tracks = np.exp(-np.square((road - 0.36) / 0.10))
    surface = smoothstep(-0.02, 0.05, road)
    image *= (1 + surface * (tracks * 0.07 + (grain - 0.5) * 0.16 + (medium - 0.5) * 0.08))[..., None]
    _blend(image, ROAD_LINE, 0.75 * smoothstep(0.035, 0.012, np.abs(road - 0.10)))

    yield 0.38, "Shaping the river"
    # River: dry sand, wet sand, then water that gets darker with depth.
    river = upsample(distance_field(world.rivers, world.cols, world.rows, COARSE), height, width) + wobble * 0.55
    _blend(image, SAND, 0.95 * smoothstep(-0.55, -0.22, river + wobble * 0.4))
    _blend(image, WET_SAND, smoothstep(-0.20, -0.02, river))
    water = smoothstep(-0.02, 0.05, river)
    _blend(image, WATER_SHALLOW, water)
    _blend(image, WATER_MIDDLE, smoothstep(0.05, 0.42, river))
    _blend(image, WATER_DEEP, 0.9 * smoothstep(0.35, 1.3, river + (medium - 0.5) * 0.5))
    yield 0.44, "Adding river banks"
    # The bank facing the light throws a thin shadow on the water; the other one glows.
    bank_y, bank_x = np.gradient(river)
    facing = np.clip((bank_x + bank_y) * cell, -1, 1)
    image *= (1 - water * np.exp(-np.square(river / 0.22)) * facing * 0.26)[..., None]
    _blend(image, (232, 244, 238), 0.45 * np.exp(-np.square((river - 0.05) / 0.035)))
    image *= (1 + water * (fine - 0.5) * 0.10)[..., None]

    if fields is not None:
        fields.update(large=large, medium=medium, fine=fine, grain=grain, wobble=wobble, relief=relief,
                      road=road, river=river, paths=paths)
    pixels = np.clip(image, 0, 255).astype(np.uint8).swapaxes(0, 1)  # pygame wants [x, y]
    return pygame.surfarray.make_surface(pixels)
