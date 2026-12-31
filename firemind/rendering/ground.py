"""Paints the ground (grass, forest floor, water, road, footpaths, firebreaks) with numpy.

Every surface type is a smooth mask between 0 and 1 computed from distances and
noise, never from square cells. That is why no tile borders are visible.
"""

from collections.abc import Generator, Iterable, Sequence

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX
from firemind.rendering import cell_shapes
from firemind.rendering.palettes import PALETTES
from firemind.utils.drawing import lerp_color
from firemind.utils.noise import NoiseField, smoothstep, upsample_part
from firemind.world.terrain import Terrain
from firemind.world.world_map import Cell, House, WorldMap, distance_field, union_distance

ROADSIDE = -1.0  # more than one cell away from a road or river there is no trace of it
COARSE = cell_shapes.SAMPLES  # samples per cell for distance fields, which are smooth and cheap to enlarge
PATH_LENGTH = 12  # longest footpath in cells
NO_PATH = 99.0

# Water, sand and roads look the same in every environment; the rest comes from the palette.
SAND = (206, 188, 140)
WET_SAND = (138, 120, 84)
WATER_SHALLOW = (110, 178, 172)
WATER_MIDDLE = (56, 136, 160)
WATER_DEEP = (32, 96, 134)
ASPHALT = (92, 95, 99)
ROAD_LINE = (222, 222, 212)
FRESH_SOIL = (112, 84, 58)  # firebreaks


def _blend(image: np.ndarray, color, amount: np.ndarray) -> None:
    """Mix a colour into the image in place; `amount` is a 0..1 mask."""
    for channel in range(3):
        image[..., channel] += (color[channel] - image[..., channel]) * amount


def _footpath_distance(world: WorldMap, house: House, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance to the footpath that links the front door with the nearest road,
    or with the village square when there is no road nearby."""
    distance = np.full(x.shape, NO_PATH, dtype=np.float32)
    ax, ay = house.door
    if world.roads:
        roads = np.concatenate([road.points for road in world.roads])
        gaps = np.hypot(roads[:, 0] - ax, roads[:, 1] - ay)
    if world.roads and gaps.min() < PATH_LENGTH:
        bx, by = roads[gaps.argmin()]
    else:
        near = [centre for centre in world.villages if np.hypot(centre[0] - ax, centre[1] - ay) < PATH_LENGTH]
        if not near:
            return distance  # a lonely house in the wilderness
        bx, by = min(near, key=lambda centre: np.hypot(centre[0] - ax, centre[1] - ay))
        np.minimum(distance, np.maximum(0, np.hypot(x - bx, y - by) - 0.9), out=distance)  # the square
    length2 = max((bx - ax) ** 2 + (by - ay) ** 2, 1e-6)
    # Project each sample onto the segment door -> target.
    t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length2, 0, 1)
    return np.minimum(distance, np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)))


Part = tuple[slice, slice]  # rows and columns of a picture


def paint_ground(world: WorldMap) -> Generator[tuple[float, str], None, pygame.Surface]:
    """The ground of a whole map. Generator: yields (progress, description) between steps, returns the image."""
    return (yield from GroundPainter(world).paint(world.terrain))


class GroundPainter:
    """Paints the ground of one map, or later any part of it again after the terrain was edited.

    Everything random and all distances belong to the map and stay the same. A repainted part
    therefore fits exactly to its surroundings.
    """

    def __init__(self, world: WorldMap):
        self.world = world
        self.shape = world.rows * GROUND_CELL_PX, world.cols * GROUND_CELL_PX
        self._noise: dict[str, NoiseField] = {}
        self._distance: dict[str, np.ndarray] = {}  # COARSE samples per cell
        self._house_paths: dict[House, np.ndarray] = {}
        y, x = np.mgrid[0:world.rows, 0:world.cols]
        self._all_cells = y.ravel(), x.ravel()
        self._river_cells = union_distance(world.rivers, x + 0.5, y + 0.5) > 0  # water made by the generator
        self._river = distance_field(world.rivers, world.cols, world.rows, COARSE)
        self._distance["rivers"] = self._river.copy()
        self._distance["firebreaks"] = np.full_like(self._river, cell_shapes.OUTSIDE)
        self.has_edited_water = np.zeros(world.terrain.shape, dtype=bool)  # painted or filled up water is close
        self.water_version = 0  # counts the changes of painted or filled up water
        self.set_houses(world.houses)
        self.set_terrain(world.terrain)

    def forget_whole_fields(self) -> None:
        """Release the large arrays; from now on parts are calculated from the small ones."""
        for noise in self._noise.values():
            noise.values = None

    def _create_noise(self) -> Generator[tuple[float, str], None, None]:
        rng = np.random.default_rng((self.world.seed, 1))  # separate stream: does not affect the map
        # name -> (size of the largest blobs in cells, octaves). The order must not change.
        sizes = {"large": (PALETTES[self.world.config.environment].patch_size, 3), "medium": (1.6, 3), "fine": (0.35, 2),
                 "grain": (0.07, 1), "height": (6, 3)}
        for name, (cells, octaves) in sizes.items():
            self._noise[name] = NoiseField(*self.shape, cells * GROUND_CELL_PX, octaves, rng)
            yield 0.08, "Preparing textures"

    # --- Distances ---------------------------------------------------------------------------
    def _distances(self, name: str, part: Part) -> np.ndarray:
        """Distance to the footpaths, roads, water or firebreaks for every pixel of the part."""
        if name not in self._distance:  # roads never change
            self._distance[name] = distance_field(getattr(self.world, name), self.world.cols, self.world.rows, COARSE)
        return upsample_part(self._distance[name], *self.shape, part)

    def set_houses(self, houses: Sequence[House]) -> np.ndarray:
        """Lay the footpaths for these houses. Returns the cells [row, col] in which a path has changed."""
        world, new = self.world, np.full((self.world.rows * COARSE, self.world.cols * COARSE), NO_PATH, dtype=np.float32)
        y, x = (np.mgrid[0:new.shape[0], 0:new.shape[1]].astype(np.float32) + 0.5) / COARSE
        for house in houses:
            if house not in self._house_paths:
                self._house_paths[house] = _footpath_distance(world, house, x, y)
            np.minimum(new, self._house_paths[house], out=new)
        old = self._distance.get("paths", new)
        self._distance["paths"] = new
        changed = (new != old) & (np.minimum(new, old) < 1)
        return changed.reshape(world.rows, COARSE, world.cols, COARSE).any(axis=(1, 3))

    def set_terrain(self, terrain: np.ndarray, changed: Iterable[Cell] | None = None) -> None:
        """Give painted water and firebreaks their shape, for the whole map or only around some changed cells.

        A river is a smooth curve and not made of cells. Therefore only the difference is calculated from cells:
        painted water is added to the river, and filled up parts are taken away from it.
        """
        water, painted, filled = terrain == Terrain.WATER, self.painted_water(terrain), self.filled_water(terrain)
        firebreak = terrain == Terrain.FIREBREAK
        if changed is None:
            rows, cols = np.nonzero(cell_shapes.windows(painted | filled | firebreak, *self._all_cells).any(axis=1)
                                    .reshape(terrain.shape))
        else:
            reach = range(-cell_shapes.REACH, cell_shapes.REACH + 1)
            near = {(row + dy, col + dx) for col, row in changed for dy in reach for dx in reach}
            near = [(row, col) for row, col in near if 0 <= row < terrain.shape[0] and 0 <= col < terrain.shape[1]]
            rows, cols = np.array(near, dtype=int).reshape(-1, 2).T
        if not len(rows):
            return
        painted, filled, water, firebreak = (cell_shapes.windows(grid, rows, cols)
                                             for grid in (painted, filled, water, firebreak))
        self.has_edited_water[rows, cols] = (painted | filled).any(axis=1)
        self.water_version += 1

        river = _samples_by_cell(self._river)[rows, cols].reshape(len(rows), -1)
        distance = np.maximum(river, cell_shapes.signed_distance(water, painted))
        # Around filled up cells the shore follows the remaining water cells, farther away the old river bank.
        shore = cell_shapes.signed_distance(water) + 1.5 * np.maximum(cell_shapes.nearest(filled) - 0.5, 0)
        distance = np.where(filled.any(axis=1)[:, None], np.minimum(distance, shore), distance)
        edited, shape = self.has_edited_water[rows, cols], (len(rows), COARSE, COARSE)
        _samples_by_cell(self._distance["rivers"])[rows, cols] = np.where(edited[:, None], distance, river).reshape(shape)
        _samples_by_cell(self._distance["firebreaks"])[rows, cols] = cell_shapes.signed_distance(firebreak).reshape(shape)

    def painted_water(self, terrain: np.ndarray) -> np.ndarray:
        """Water cells that do not belong to a generated river."""
        return (terrain == Terrain.WATER) & ~self._river_cells

    def filled_water(self, terrain: np.ndarray) -> np.ndarray:
        """Cells of a generated river that are land now."""
        return self._river_cells & ~np.isin(terrain, (Terrain.WATER, Terrain.ROAD, Terrain.BRIDGE))

    def water_at(self, x, y) -> np.ndarray:
        """Distance to the shore at some positions in cells: positive in the water."""
        field = self._distance["rivers"]
        return field[np.clip((np.asarray(y) * COARSE).astype(int), 0, field.shape[0] - 1),
                     np.clip((np.asarray(x) * COARSE).astype(int), 0, field.shape[1] - 1)]

    def borders(self, part: Part, wobble: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Everything that decides where the ground can burn, see burned_ground.scorchable()."""
        if wobble is None:
            wobble = _wobble(self._noise["medium"].part(part), self._noise["fine"].part(part))
        return {"wobble": wobble, "road": self._distances("roads", part),
                "river": self._distances("rivers", part) + wobble * 0.55,
                "paths": self._distances("paths", part) + wobble * 0.45,
                "firebreak": self._distances("firebreaks", part) + wobble * 0.5}

    # --- Painting ------------------------------------------------------------------------------
    def paint(self, terrain: np.ndarray, part: Part | None = None, fields: dict[str, np.ndarray] | None = None
              ) -> Generator[tuple[float, str], None, pygame.Surface]:
        """Paint the ground for a terrain grid, by default for the whole map.

        `fields` receives the noise and distance fields, so that burned_ground.py can paint the same land.
        At the edge of a part the relief is slightly inexact, so callers cut off a small margin.
        """
        palette, cell = PALETTES[self.world.config.environment], GROUND_CELL_PX
        part = part or np.s_[0:self.shape[0], 0:self.shape[1]]
        if not self._noise:
            yield from self._create_noise()

        def mask(*types: Terrain) -> np.ndarray:
            return upsample_part(np.isin(terrain, types), *self.shape, part)

        large, medium, fine, grain = (self._noise[name].part(part) for name in ("large", "medium", "fine", "grain"))
        wobble = _wobble(medium, fine)
        borders = self.borders(part, wobble)

        yield 0.12, "Painting meadows"
        # Grass: large meadows of different greens with dry patches.
        image = np.empty((*large.shape, 3), dtype=np.float32)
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
        slope_y, slope_x = np.gradient(self._noise["height"].part(part))
        relief = -(slope_x + slope_y) * cell
        image *= (1 + np.clip(relief * 0.55, -0.12, 0.12)
                  + (fine - 0.5) * (0.14 * palette.roughness) + (grain - 0.5) * (0.12 * palette.roughness))[..., None]

        yield 0.28, "Laying footpaths"
        # Village: worn ground near the houses and footpaths to the road.
        _blend(image, palette.dirt, 0.55 * smoothstep(0.3, 0.8, mask(Terrain.BUILDING) + wobble * 0.5))
        _blend(image, palette.dirt, 0.9 * smoothstep(0.30, 0.15, borders["paths"]))
        if borders["firebreak"].max() > ROADSIDE:
            self._paint_firebreaks(image, borders["firebreak"], medium, fine, grain)

        yield 0.34, "Paving roads"
        # Road: gravel shoulder, asphalt with worn tracks, and edge lines.
        road = borders["road"]
        if road.max() > ROADSIDE:  # otherwise there is nothing to paint in this part
            _blend(image, palette.gravel, 0.85 * smoothstep(-0.34, -0.06, road + wobble * 0.5))
            _blend(image, ASPHALT, smoothstep(-0.03, 0.03, road))
            tracks = np.exp(-np.square((road - 0.36) / 0.10))
            surface = smoothstep(-0.02, 0.05, road)
            image *= (1 + surface * (tracks * 0.07 + (grain - 0.5) * 0.16 + (medium - 0.5) * 0.08))[..., None]
            _blend(image, ROAD_LINE, 0.75 * smoothstep(0.035, 0.012, np.abs(road - 0.10)))

        yield 0.38, "Shaping the river"
        # River: dry sand, wet sand, then water that gets darker with depth.
        river = borders["river"]
        if river.max() > ROADSIDE:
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
            fields.update(large=large, medium=medium, fine=fine, grain=grain, relief=relief, **borders)
        pixels = np.clip(image, 0, 255).astype(np.uint8).swapaxes(0, 1)  # pygame wants [x, y]
        return pygame.surfarray.make_surface(pixels)

    def _paint_firebreaks(self, image: np.ndarray, distance: np.ndarray, medium: np.ndarray, fine: np.ndarray,
                          grain: np.ndarray) -> None:
        """Bare earth: trampled grass at the edge, freshly turned soil inside, with clods and small stones."""
        palette = PALETTES[self.world.config.environment]
        earth = smoothstep(-0.10, 0.12, distance)
        _blend(image, lerp_color(palette.dirt, palette.grass_dry, 0.4), 0.55 * smoothstep(-0.32, -0.02, distance))
        _blend(image, lerp_color(palette.dirt, FRESH_SOIL, 0.45), 0.95 * earth)
        _blend(image, FRESH_SOIL, 0.55 * earth * smoothstep(0.42, 0.72, fine * 0.6 + medium * 0.4))
        _blend(image, palette.gravel, 0.5 * earth * smoothstep(0.86, 0.95, grain))
        image *= (1 + earth * ((grain - 0.5) * 0.20 + (fine - 0.5) * 0.22))[..., None]


def _wobble(medium: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Noise that makes all borders irregular."""
    return (medium - 0.5) * 0.45 + (fine - 0.5) * 0.12


def _samples_by_cell(field: np.ndarray) -> np.ndarray:
    """The same data as [row, col, sample row, sample column]; changing it changes the field."""
    rows, cols = field.shape[0] // COARSE, field.shape[1] // COARSE
    return field.reshape(rows, COARSE, cols, COARSE).swapaxes(1, 2)
