"""Paints the scorched version of the ground: same land, same relief, but after the fire.

The result is a second ground image whose transparency says where fire can leave marks. Roads,
water, sand and bridges are transparent, following their real painted shape.
Laying this image over the healthy ground therefore never touches them, whatever the cells say.
"""

from collections.abc import Generator

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX
from firemind.rendering.ground import Part, _blend
from firemind.rendering.palettes import Palette
from firemind.utils.noise import smoothstep, upsample_part
from firemind.world.terrain import Terrain
from firemind.world.world_map import House, WorldMap

CHARCOAL = (47, 43, 41)
DARK_BROWN = (70, 55, 44)
SCORCHED_SOIL = (104, 84, 63)
ASH_GRAY = (139, 134, 128)
STRAW = (150, 126, 84)

RUIN_MARGIN = 0.3, 0.8  # cells of ash around a ruin: left and top, right and bottom (where its shadow was)


def _bridge_distance(world: WorldMap, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance in cells to the nearest bridge deck including its rails (0 on the deck)."""
    distance = np.full(x.shape, 9.0, dtype=np.float32)
    for (ax, ay), (bx, by) in world.bridges:
        length = max(np.hypot(bx - ax, by - ay), 1e-6)
        ux, uy = (bx - ax) / length, (by - ay) / length
        dx, dy = x - (ax + bx) / 2, y - (ay + by) / 2
        along, across = np.abs(dx * ux + dy * uy) - length / 2 - 0.1, np.abs(dx * uy - dy * ux) - 0.9
        np.minimum(distance, np.hypot(np.maximum(along, 0), np.maximum(across, 0)), out=distance)
    return distance


def bridge_distances(world: WorldMap) -> np.ndarray | None:
    """Distance to the bridges for the whole map, 8 values per cell. None if there are no bridges."""
    if not world.bridges:
        return None
    y, x = (np.mgrid[0:world.rows * 8, 0:world.cols * 8].astype(np.float32) + 0.5) / 8
    return _bridge_distance(world, x, y)


def away_from_bridges(distances: np.ndarray | None, shape: tuple[int, int], part: Part) -> np.ndarray:
    """0 on bridges, 1 everywhere else, with a soft border, for a part of a ground with this complete shape."""
    if distances is None:
        return np.ones([wanted.stop - wanted.start for wanted in part], dtype=np.float32)
    return smoothstep(0.03, 0.25, upsample_part(distances, *shape, part))


def scorchable(fields: dict[str, np.ndarray], away: np.ndarray) -> np.ndarray:
    """How strongly fire can mark the ground at each pixel: 0 = never (road, water, firebreak ...), 1 = fully.

    `away` comes from away_from_bridges(). The vegetation plays no role here.
    """
    wobble = fields["wobble"]
    amount = smoothstep(-0.07, -0.24, fields["road"] + wobble * 0.5)
    amount *= smoothstep(-0.36, -0.50, fields["river"] + wobble * 0.4)
    amount *= 1 - 0.75 * smoothstep(0.30, 0.15, fields["paths"])
    amount *= 1 - smoothstep(-0.30, -0.04, fields["firebreak"])
    return amount * away


def paint_scorched_colors(terrain: np.ndarray, palette: Palette, fields: dict[str, np.ndarray], shape: tuple[int, int],
                          part: Part) -> Generator[None, None, np.ndarray]:
    """Colours of the burned land, [y, x, rgb], painted in several steps. Uses the noise and relief of the healthy ground.

    `shape` is the size of the whole ground and `part` the area that `fields` belongs to.
    """
    large, medium, fine, grain = (fields[name] for name in ("large", "medium", "fine", "grain"))

    def mask(*types: Terrain) -> np.ndarray:
        return upsample_part(np.isin(terrain, types), *shape, part)

    dense, sparse, bush = mask(Terrain.DENSE_FOREST), mask(Terrain.SPARSE_FOREST), mask(Terrain.BUSH)
    # Open land: brown soil with dark burned patches and pale remnants of dry grass.
    image = np.empty((*large.shape, 3), dtype=np.float32)
    image[:] = SCORCHED_SOIL
    _blend(image, palette.bare or palette.dirt, np.full_like(large, 0.16))  # soil colour of the environment
    _blend(image, DARK_BROWN, 0.85 * smoothstep(0.30, 0.68, medium * 0.65 + fine * 0.35))
    _blend(image, CHARCOAL, 0.60 * smoothstep(0.52, 0.78, fine * 0.55 + (1 - medium) * 0.45))
    _blend(image, STRAW, 0.38 * smoothstep(0.60, 0.80, large * 0.45 + fine * 0.55))
    yield
    # Forest: more fuel means darker ground and more ash.
    forest = np.clip(dense + 0.55 * sparse + 0.25 * bush, 0, 1)
    burned = smoothstep(0.10, 0.85, forest + (medium - 0.5) * 0.45)
    _blend(image, DARK_BROWN, 0.55 * burned)
    _blend(image, CHARCOAL, burned * (0.42 + 0.45 * smoothstep(0.35, 0.65, medium * 0.5 + fine * 0.5)))
    yield
    # Ash gathers in cloudy patches and thin veils.
    ash = smoothstep(0.55, 0.80, (1 - fine) * 0.5 + large * 0.2 + medium * 0.3)
    _blend(image, ASH_GRAY, ash * (0.20 + 0.42 * burned))
    yield
    # Stony ground cannot burn, it only gets dusty with soot. The rocks themselves are drawn unchanged.
    stony = smoothstep(0.22, 0.75, mask(Terrain.ROCK) + fields["wobble"] * 1.3)
    _blend(image, np.array(palette.gravel) * 0.74, 0.86 * stony)
    # Gentle relief as on the healthy ground, plus coarse ash grain and dark crumbs.
    image *= (1 + np.clip(fields["relief"] * 0.55, -0.12, 0.12) + (fine - 0.5) * 0.22 + (grain - 0.5) * 0.34)[..., None]
    _blend(image, (30, 27, 26), 0.55 * smoothstep(0.80, 0.93, grain))
    return image


def remove_old_shadows(colors: np.ndarray, opacity: np.ndarray, away: np.ndarray, clean: np.ndarray,
                       shadows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shadows of healthy plants also fall on sand, water and roads, which do not burn.

    There the burned ground shows the `clean` ground without shadows, so that no tree
    leaves its shadow behind. Returns the new colours and opacity.
    """
    total = np.maximum(opacity, np.clip(shadows * 8, 0, 1) * away)
    share = (opacity / np.maximum(total, 1e-6))[..., None]
    return clean + (colors - clean) * share, total


def attach_opacity(image: pygame.Surface, opacity: np.ndarray) -> pygame.Surface:
    """Copy of an image with the given 0..1 opacity [y, x]."""
    result = image.convert_alpha()
    pygame.surfarray.pixels_alpha(result)[:] = np.rint(np.clip(opacity, 0, 1) * 255).astype(np.uint8).T
    return result


def ruin_area(house: House, shape: tuple[int, int]) -> pygame.Rect:
    """Pixels of the ground (complete shape: rows, columns) that ruin_ground() paints."""
    cell = GROUND_CELL_PX
    before, after = RUIN_MARGIN
    area = pygame.Rect(round((house.col - before) * cell), round((house.row - before) * cell),
                       round((house.cols + before + after) * cell), round((house.rows + before + after) * cell))
    return area.clip((0, 0, shape[1], shape[0]))


def ruin_ground(house: House, area: pygame.Rect, ground: pygame.Surface, opacity: np.ndarray, fine: np.ndarray
                ) -> pygame.Surface:
    """Irregular patch of ash around a destroyed house. It also hides the shadow of the lost roof.

    `area` comes from ruin_area(); the other values are the burned ground of exactly this area.
    """
    cell = GROUND_CELL_PX
    before, after = RUIN_MARGIN
    y, x = np.mgrid[area.top:area.bottom, area.left:area.right].astype(np.float32) / cell
    # Distance to the border of the patch, in cells; the noise frays the border.
    inside = np.minimum.reduce((x - house.col + before, house.col + house.cols + after - x,
                                y - house.row + before, house.row + house.rows + after - y))
    soft = smoothstep(0.02, 0.34, inside + (fine - 0.5) * 0.6)
    # Rounded corners look more natural than a rectangle.
    cx, cy = area.centerx / cell, area.centery / cell
    corner = (np.abs(x - cx) / (area.width / 2 / cell)) ** 4 + (np.abs(y - cy) / (area.height / 2 / cell)) ** 4
    return attach_opacity(ground, soft * smoothstep(1.10, 0.62, corner) * opacity)


def ruin_ground_position(house: House) -> tuple[float, float]:
    """Top left corner of ruin_ground() in cells (it is cut off at the border of the map)."""
    return max(0.0, house.col - RUIN_MARGIN[0]), max(0.0, house.row - RUIN_MARGIN[0])
