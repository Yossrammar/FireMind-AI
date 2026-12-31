"""Paints the healthy map: ground, soft shadows, road markings, tufts, bridges, plants, rocks and houses.

The same code paints the whole map while it is loaded and small parts of it while it is edited:

    whole map:  paint() + draw_objects()
    editing:    set_cell() and set_houses() change the content, paint(cells) + draw_objects(cells) renew the picture

A picture depends only on the map, the terrain and the plants, never on the order of the edits.
"""

import math
from collections.abc import Generator, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX, WORLD_CELL_PX
from firemind.rendering.ground import GroundPainter, Part
from firemind.rendering.scaling import enlarge_part
from firemind.rendering.sprites import SpriteLibrary, paint_bridge, paint_house, soft_shadow
from firemind.utils.drawing import blank
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import FAR, Bridge, Cell, House, Prop, WorldMap, distance_field, union_distance

PX = WORLD_CELL_PX
TUFTS = {Terrain.GRASS: 9, Terrain.BUSH: 7, Terrain.SPARSE_FOREST: 5, Terrain.ROCK: 2}  # blades of grass per cell
SHAPED = {Terrain.WATER, Terrain.FIREBREAK}  # terrain with an outline of its own, see cell_shapes.py
OBJECT_REACH = 2  # no plant, rock or shadow reaches farther than this many cells
EDIT_REACH = 2    # so far around an edited cell the healthy picture changes (blended ground, crowns, shadows)


@dataclass(slots=True, eq=False)
class SceneObject:
    """A tree, bush, rock or house in the painted map. x and y are its centre in cells."""
    image: pygame.Surface
    x: float
    y: float
    kind: str                             # "tree", "bush", "rock" or "house"
    prop: Prop | None = None              # not for houses
    house: int = -1                       # index in MapPainter.houses, -1 for everything else
    burned: pygame.Surface | None = None  # None: fire does not change it (rocks)
    log: tuple[pygame.Surface, float, float] | None = None  # trunk on the ground (image, x, y) if the tree falls

    @property
    def row(self) -> int:
        return int(self.y)

    @property
    def col(self) -> int:
        return int(self.x)

    def place(self, image: pygame.Surface) -> tuple[int, int]:
        return round(self.x * PX - image.get_width() / 2), round(self.y * PX - image.get_height() / 2)


class ShadowLibrary:
    """Soft shadows in the resolution of the ground, each one made only once."""

    def __init__(self):
        self._shadows: dict[tuple, tuple] = {}

    def get(self, image: pygame.Surface, alpha: int, strength: int) -> pygame.Surface:
        key = id(image), alpha, strength
        if key not in self._shadows:
            size = [max(1, side * GROUND_CELL_PX // PX) for side in image.get_size()]
            shadow = soft_shadow(pygame.transform.smoothscale(image, size), alpha, strength)
            self._shadows[key] = shadow, image  # keeping the image keeps its id unique
        return self._shadows[key][0]


def shadow_layer(size: tuple[int, int], origin: tuple[int, int],
                 shadows: Iterable[tuple[pygame.Surface, float, float]]) -> pygame.Surface:
    """Collect shadows (image, x and y of the centre in cells) in one layer that begins at the pixel `origin`.

    Taking the maximum instead of adding keeps overlapping shadows from turning black.
    """
    layer = blank(*size)
    for shadow, x, y in shadows:
        left = int(x * GROUND_CELL_PX - shadow.get_width() / 2) - origin[0]
        top = int(y * GROUND_CELL_PX - shadow.get_height() / 2) - origin[1]
        layer.blit(shadow, (left, top), special_flags=pygame.BLEND_RGBA_MAX)
    return layer


def finish(steps: Generator):
    """Run a step-by-step painter to its end and return its result."""
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return finished.value


class MapPainter:
    def __init__(self, world: WorldMap, sprites: SpriteLibrary):
        self.world = world                    # as generated; only its unchangeable parts are used after an edit
        self.sprites = sprites
        self.terrain = world.terrain.copy()   # as painted
        self.whole = pygame.Rect(0, 0, world.cols, world.rows)
        self.ground = GroundPainter(world)
        self.shadows = ShadowLibrary()
        self._known_houses: dict[House, SceneObject] = {}
        self.house_list = world.houses
        self.set_houses(world.houses)
        self._objects: dict[Cell, list[SceneObject]] = {}  # plants and rocks
        for kind, props in (("tree", world.trees), ("bush", world.bushes), ("rock", world.rocks)):
            for prop in props:
                self._objects.setdefault((int(prop.x), int(prop.y)), []).append(self._object(kind, prop))
        self._markings = []  # outlines of the dashes on the roads, with the pixels they touch
        for outline in (dash for road in world.roads for dash in self._centre_line(road)):
            low, high = outline.min(axis=0), outline.max(axis=0)
            self._markings.append((outline, pygame.Rect(low - 2, high - low + 5)))
        self._bridges = [image for bridge in world.bridges for image in _paint_bridge(bridge)]
        self._generated_details: dict[Cell, list] | None = None  # created when they are painted first
        self._edited_details: dict[Cell, list] = {}
        self._changed_cells: set[Cell] = set()  # their water and firebreaks still need a new shape
        self.changed_borders = np.zeros(world.terrain.shape, dtype=bool)  # here other ground can burn than before
        # Cells whose tufts are certainly not on a road or in the water; the others need an exact check.
        self._is_open = np.logical_and(*(distance_field(paths, world.cols, world.rows, 1) < -2.5
                                         for paths in (world.roads, world.rivers)))

    # --- Content of the cells ------------------------------------------------------------------
    def _object(self, kind: str, prop: Prop) -> SceneObject:
        sprites = self.sprites
        image = (sprites.trees[prop.kind, prop.size, prop.variant] if kind == "tree" else
                 (sprites.bushes if kind == "bush" else sprites.rocks)[prop.size, prop.variant])
        return SceneObject(image, prop.x, prop.y, kind, prop)

    def set_cell(self, cell: Cell, terrain: Terrain, plants: Iterable[Prop]) -> None:
        """Give a cell another content. The picture changes only when the surroundings are painted again."""
        col, row = cell
        if terrain != self.terrain[row, col] and SHAPED & {terrain, Terrain(int(self.terrain[row, col]))}:
            self._changed_cells.add(cell)
            near = pygame.Rect(cell, (1, 1)).inflate(2 * EDIT_REACH, 2 * EDIT_REACH).clip(self.whole)
            self.changed_borders[window(near)] = True
        self.terrain[row, col] = terrain
        kind = "tree" if terrain in FOREST_TYPES else "bush" if terrain == Terrain.BUSH else "rock"
        self._objects[cell] = [self._object(kind, prop) for prop in plants]
        if terrain == self.world.terrain[row, col]:
            self._edited_details.pop(cell, None)  # the generated tufts are correct again
        else:
            rng = np.random.default_rng((self.world.seed, 3, col, row))  # the same tufts whenever this is painted
            details = self._cell_details(col, row, terrain, rng)
            near_road = near_water = np.full(len(details), FAR)  # the water is checked while painting
            if not self._is_open[row, col]:
                near_road = union_distance(self.world.roads, [d[1] for d in details], [d[2] for d in details])
            self._edited_details[cell] = _placed(details, near_road, near_water)

    def set_houses(self, houses: Sequence[House]) -> np.ndarray:
        """Exchange the houses. Returns the cells [row, col] whose picture changes because of the houses or footpaths."""
        old = self.house_list
        for house in houses:
            if house not in self._known_houses:
                self._known_houses[house] = SceneObject(paint_house(house), house.col + house.cols / 2,
                                                        house.row + house.rows / 2, "house")
        self.house_list = tuple(houses)
        self.houses = [self._known_houses[house] for house in houses]
        for i, item in enumerate(self.houses):
            item.house = i
        changed = self.ground.set_houses(houses)
        for house in set(old) ^ set(houses):
            place = pygame.Rect(house.col, house.row, house.cols, house.rows)
            changed[window(place.inflate(2 * EDIT_REACH, 2 * EDIT_REACH).clip(self.whole))] = True
        return changed

    def update_shapes(self) -> None:
        """Calculate the outlines of water and firebreaks around the cells that have changed."""
        if self._changed_cells:
            self.ground.set_terrain(self.terrain, self._changed_cells)
            self._changed_cells.clear()

    def objects_near(self, cells: pygame.Rect, reach: int = OBJECT_REACH) -> list[SceneObject]:
        """All objects around some cells from top to bottom, so that nearer ones are drawn over farther ones."""
        near = cells.inflate(2 * reach, 2 * reach).clip(self.whole)
        items = [item for row in range(near.top, near.bottom) for col in range(near.left, near.right)
                 for item in self._objects.get((col, row), ())]
        items += [item for item, house in zip(self.houses, self.house_list)
                  if near.colliderect((house.col, house.row, house.cols, house.rows))]
        return sorted(items, key=lambda item: (item.y, item.x))

    # --- Painting --------------------------------------------------------------------------------
    def ground_area(self, cells: pygame.Rect) -> pygame.Rect:
        """Pixels of the ground that are painted for some cells: a little more, because the relief and the
        enlarging need the neighbouring pixels."""
        return pixels(cells, GROUND_CELL_PX).inflate(8, 8).clip(pixels(self.whole, GROUND_CELL_PX))

    def paint(self, cells: pygame.Rect | None = None, fields: dict[str, np.ndarray] | None = None
              ) -> Generator[tuple[float, str], None, pygame.Surface]:
        """The given cells (default: the whole map) without plants, rocks and houses.

        Generator: yields (progress, description) between steps and returns the image. `fields` receives
        everything that burned_ground.py needs, for all pixels of ground_area().
        """
        self.update_shapes()
        cells = cells or self.whole
        area = self.ground_area(cells)
        ground = yield from self.ground.paint(self.terrain, window(area), fields)
        yield 0.50, "Casting shadows"
        if fields is not None:
            fields["clean"] = pygame.surfarray.array3d(ground).swapaxes(0, 1).astype(np.float32)
        plant_shadows = self._add_shadows(ground, area.topleft, self.objects_near(cells))
        if fields is not None:
            fields["plant_shadows"] = plant_shadows
        yield 0.60, "Adding road and meadow details"
        # A few pixels more, because lines that are cut off by the border of an image look different there.
        whole, wanted = pixels(self.whole, PX), pixels(cells, PX)
        larger = wanted.inflate(8, 8).clip(whole)
        image = enlarge_part(ground.convert(), area.topleft, self.ground.shape[::-1], whole.size, larger)
        self._add_details(image, cells, larger)
        return image if larger == wanted else image.subsurface(wanted.move(-larger.left, -larger.top))

    def draw_objects(self, image: pygame.Surface, cells: pygame.Rect | None = None) -> None:
        """Add plants, rocks and houses to an image made by paint()."""
        cells = cells or self.whole
        blits = []
        for item in self.objects_near(cells):
            left, top = item.place(item.image)
            blits.append((item.image, (left - cells.left * PX, top - cells.top * PX)))
        image.blits(blits, False)

    def _add_shadows(self, ground: pygame.Surface, origin: tuple[int, int], objects: list[SceneObject]) -> np.ndarray:
        """Returns the strength (0..1) of the plant shadows, which disappear when the plants burn."""
        kinds = {"tree": (0.22, 125), "bush": (0.08, 105), "rock": (0.10, 125)}  # offset in cells, darkness
        plants, others = [], []
        for item in objects:
            if item.kind == "house":  # a stretched shadow makes the house look tall
                shadow = self.shadows.get(item.image, 135, 3)
                others += [(shadow, item.x + offset, item.y + offset) for offset in (0.12, 0.26, 0.40)]
            else:
                offset, alpha = kinds[item.kind]
                (others if item.kind == "rock" else plants).append(
                    (self.shadows.get(item.image, alpha, 3), item.x + offset, item.y + offset))
        layer = shadow_layer(ground.get_size(), origin, plants)
        plant_shadows = pygame.surfarray.array_alpha(layer).T.astype(np.float32) / 255
        layer.blit(shadow_layer(ground.get_size(), origin, others), (0, 0), special_flags=pygame.BLEND_RGBA_MAX)
        ground.blit(layer, (0, 0))
        return plant_shadows

    # --- Road markings, tufts, flowers and bridges ---------------------------------------------------
    def _add_details(self, image: pygame.Surface, cells: pygame.Rect, area: pygame.Rect) -> None:
        """`image` shows the pixels `area` of the map, slightly more than the `cells`."""
        left, top = area.topleft
        for outline, touched in self._markings:
            if touched.colliderect(area):
                shifted = (outline - (left, top)).tolist()
                pygame.draw.polygon(image, (232, 200, 116), shifted)
                pygame.draw.aalines(image, (232, 200, 116), True, shifted)
        if self._generated_details is None:
            self._generated_details = self._create_details()
        near = cells.inflate(2 * OBJECT_REACH, 2 * OBJECT_REACH).clip(self.whole)
        blits = []
        for row in range(near.top, near.bottom):
            for cell in ((col, row) for col in range(near.left, near.right)):
                details = self._edited_details.get(cell)
                near_water = self.ground.has_edited_water[row, cell[0]] or (details and not self._is_open[row, cell[0]])
                if details is None:
                    details = self._generated_details.get(cell, ())
                blits += self._on_land(details) if near_water else details
        blits += self._bridges
        image.blits([(sprite, (x - left, y - top)) for sprite, (x, y) in blits], False)

    def _on_land(self, details: list[tuple]) -> list[tuple]:
        return [(sprite, (x, y)) for sprite, (x, y) in details
                if self.ground.water_at((x + sprite.get_width() / 2) / PX, (y + sprite.get_height() / 2) / PX) < -0.5]

    def _cell_details(self, col: int, row: int, terrain: int, rng: np.random.Generator) -> list[tuple]:
        """Tufts of grass and flowers of one cell: (image, x, y)."""
        sprites, palette, details = self.sprites, self.sprites.palette, []
        for _ in range(round(TUFTS.get(terrain, 0) * palette.tuft_density)):
            sprite = sprites.tufts[rng.integers(len(sprites.tufts))]
            details.append((sprite, col + rng.random(), row + rng.random()))
        if terrain == Terrain.GRASS and rng.random() < palette.flower_chance:  # small groups of one flower type
            flower = sprites.flowers[rng.integers(len(sprites.flowers))]
            cx, cy = col + rng.random(), row + rng.random()
            details += [(flower, cx + dx, cy + dy) for dx, dy in rng.normal(0, 0.2, (rng.integers(3, 9), 2))]
        return details

    def _create_details(self) -> dict[Cell, list]:
        """Tufts and flowers of the generated map."""
        world, samples = self.world, 8
        rng = np.random.default_rng((world.seed, 3))
        fields = [distance_field(paths, world.cols, world.rows, samples) for paths in (world.roads, world.rivers)]
        result = {}
        for (row, col), value in np.ndenumerate(world.terrain):
            details = self._cell_details(col, row, value, rng)
            if details:
                x, y = (np.array([d[i] for d in details], dtype=np.float32) for i in (1, 2))
                # Flower groups may reach slightly past the map border, hence the clipping.
                column = np.clip(x * samples, 0, world.cols * samples - 1).astype(int)
                line = np.clip(y * samples, 0, world.rows * samples - 1).astype(int)
                result[col, row] = _placed(details, *(field[line, column] for field in fields))
        return result

    def _centre_line(self, road) -> list[np.ndarray]:
        """Outlines of the dashes in the middle of a road; every dash follows the curve."""
        others = tuple(other for other in self.world.roads if other is not road)
        junction = union_distance(others, *road.points.T) > -0.15  # no markings inside junctions
        points, dashes = road.points * PX, []
        for start in range(0, len(points) - 3, 6):
            if junction[start:start + 4].any():
                continue
            curve = points[start:start + 4]
            direction = np.gradient(curve, axis=0)
            direction /= np.hypot(*direction.T)[:, None]
            side = np.column_stack((-direction[:, 1], direction[:, 0])) * 1.6
            dashes.append(np.vstack((curve + side, (curve - side)[::-1])))
        return dashes


def _placed(details: list[tuple], near_road: np.ndarray, near_water: np.ndarray) -> list[tuple]:
    """Turn (image, x, y) into images with their pixel position; nothing grows on roads or in the water."""
    return [(sprite, (int(x * PX) - sprite.get_width() // 2, int(y * PX) - sprite.get_height() // 2))
            for (sprite, x, y), road, water in zip(details, near_road, near_water) if road < -0.25 and water < -0.5]


def _paint_bridge(bridge: Bridge) -> list[tuple[pygame.Surface, tuple[int, int]]]:
    """Shadow and deck of a bridge with their positions."""
    (ax, ay), (bx, by) = bridge
    deck = paint_bridge(math.hypot(bx - ax, by - ay) * PX, 1.5 * PX)
    deck = pygame.transform.rotozoom(deck, -math.degrees(math.atan2(by - ay, bx - ax)), 1.0)
    centre = pygame.Vector2((ax + bx) / 2, (ay + by) / 2) * PX
    # The shadow falls sideways onto the water, never along the road.
    direction = pygame.Vector2(bx - ax, by - ay).normalize()
    side = direction.rotate(90) if direction.rotate(90).dot((1, 1)) > 0 else direction.rotate(-90)
    shadow = soft_shadow(pygame.transform.smoothscale_by(deck, 0.86), 130, 6)
    return [(shadow, shadow.get_rect(center=centre + side * 26).topleft), (deck, deck.get_rect(center=centre).topleft)]


def pixels(cells: pygame.Rect, cell: int) -> pygame.Rect:
    """The same rectangle in pixels of an image with `cell` pixels per cell."""
    return pygame.Rect(cells.left * cell, cells.top * cell, cells.width * cell, cells.height * cell)


def window(area: pygame.Rect) -> Part:
    """The same rectangle as rows and columns of an array."""
    return np.s_[area.top:area.bottom, area.left:area.right]


def paint_healthy_map(world: WorldMap, sprites: SpriteLibrary) -> pygame.Surface:
    """Only the picture of a (small) map, in one go and without anything needed for fire."""
    painter = MapPainter(world, sprites)
    image = finish(painter.paint())
    painter.draw_objects(image)
    return image
