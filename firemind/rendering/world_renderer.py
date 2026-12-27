"""Draws the map. All static artwork is painted once into one large image.

Layers, bottom to top:
    cached:     ground -> soft shadows -> road markings, tufts -> bridge -> props and houses
                (burned_landscape.py repaints the parts of this image that the fire has changed)
    per frame:  scaled view -> animated water -> animated fire -> grid -> hover and selection
"""

import math
from collections.abc import Iterator
from time import perf_counter

import numpy as np
import pygame

from firemind import config
from firemind.camera import Camera
from firemind.rendering.burned_landscape import BurnedLandscape, SceneObject, rescale_part
from firemind.rendering.fire_effects import FireEffects
from firemind.rendering.fire_sprites import prepare_fire_sprites
from firemind.rendering.ground import paint_ground
from firemind.rendering.sprites import SpriteLibrary, paint_bridge, paint_house, soft_shadow
from firemind.rendering.water import WaterAnimation
from firemind.simulation.engine import FireSimulation
from firemind.utils.drawing import blank
from firemind.world.terrain import Terrain
from firemind.world.world_map import Bridge, WorldMap, distance_field, union_distance

# The world image is also stored in smaller copies. Shrinking a copy that is
# already close to the wanted zoom is faster and looks better.
LEVELS = (64, 48, 32, 24, 16)
PX = config.WORLD_CELL_PX
EXACT_COPY_LIMIT = 12_000_000  # largest whole-map copy, in pixels (4 bytes each), kept at the current zoom


class WorldRenderer:
    def __init__(self, world: WorldMap, sprites: SpriteLibrary):
        self.world = world
        self.sprites = sprites
        self.levels: dict[int, pygame.Surface] = {}
        self._view: pygame.Surface | None = None
        self._view_position = (0, 0)
        self._view_source = PX, pygame.Rect(0, 0, 0, 0)  # stored copy and the part of it shown by _view
        self._view_key = None
        self._last_move = 0.0
        self._exact: pygame.Surface | None = None  # whole map at the current zoom
        self._exact_scale = 0.0
        self.landscape = BurnedLandscape(world, sprites)
        self._grid: pygame.Surface | None = None
        self._grid_key = None

    # --- Building the cached image -------------------------------------------
    def build(self) -> Iterator[tuple[float, str]]:
        """Paint the world step by step, yielding (progress, description).

        Being a generator, it lets the window stay responsive between steps.
        """
        yield 0.05, "Preparing textures"
        fields: dict[str, np.ndarray] = {}
        ground = yield from paint_ground(self.world, fields)
        yield 0.50, "Casting shadows"
        houses = [(house, paint_house(house)) for house in self.world.houses]
        fields["clean"] = pygame.surfarray.array3d(ground).swapaxes(0, 1).astype(np.float32)
        fields["plant_shadows"] = self._add_shadows(ground, houses)
        yield 0.60, "Adding road and meadow details"
        size = (self.world.cols * PX, self.world.rows * PX)
        image = pygame.transform.smoothscale(ground.convert(), size)
        self._add_ground_details(image)
        for bridge in self.world.bridges:
            self._add_bridge(image, bridge)
        yield 0.70, "Preparing scorched earth"
        objects = self._scene_objects(houses)
        for _ in self.landscape.prepare_ground(fields, objects):
            yield 0.72, "Preparing scorched earth"
        fields.clear()  # large arrays that are not needed any more
        yield 0.75, "Planting trees"
        base = image.copy()  # the map without objects; burned areas are painted on it
        image.blits([(item.image, item.place(item.image)) for item in objects], False)
        yield 0.86, "Preparing fire effects"
        for _ in prepare_fire_sprites():
            yield 0.87, "Preparing fire effects"
        self.effects = FireEffects(self.world)
        yield 0.90, "Preparing zoom levels"
        originals = {}
        for cell in LEVELS:
            target = (self.world.cols * cell, self.world.rows * cell)
            originals[cell] = image if cell == PX else pygame.transform.smoothscale(image, target)
        yield 0.95, "Preparing burned objects"
        self.landscape.prepare_objects(base, originals, objects)
        self.levels = self.landscape.levels
        self.water = [WaterAnimation(self.world, i) for i in range(len(self.world.rivers))]
        yield 1.0, "Ready"

    def _add_shadows(self, ground: pygame.Surface, houses) -> np.ndarray:
        """Collect all shadows in one layer. Taking the maximum instead of adding
        keeps overlapping shadows from turning black. Returns the strength (0..1) of the
        plant shadows, which disappear when the plants burn."""
        cell = config.GROUND_CELL_PX
        layer = blank(*ground.get_size())
        cache: dict[int, pygame.Surface] = {}

        def cast(sprite: pygame.Surface, x: float, y: float, offset: float, alpha: int) -> None:
            shadow = cache.get(id(sprite))
            if shadow is None:
                half = pygame.transform.smoothscale(
                    sprite, (max(1, sprite.get_width() * cell // PX), max(1, sprite.get_height() * cell // PX)))
                shadow = cache[id(sprite)] = soft_shadow(half, alpha, 3)
            position = ((x + offset) * cell - shadow.get_width() / 2, (y + offset) * cell - shadow.get_height() / 2)
            layer.blit(shadow, position, special_flags=pygame.BLEND_RGBA_MAX)

        for tree in self.world.trees:
            cast(self.sprites.trees[tree.kind, tree.size, tree.variant], tree.x, tree.y, 0.22, 125)
        for bush in self.world.bushes:
            cast(self.sprites.bushes[bush.size, bush.variant], bush.x, bush.y, 0.08, 105)
        plant_shadows = pygame.surfarray.array_alpha(layer).T.astype(np.float32) / 255
        for rock in self.world.rocks:
            cast(self.sprites.rocks[rock.size, rock.variant], rock.x, rock.y, 0.10, 125)
        for house, sprite in houses:
            for offset in (0.12, 0.26, 0.40):  # a stretched shadow makes the house look tall
                cast(sprite, house.col + house.cols / 2, house.row + house.rows / 2, offset, 135)
        ground.blit(layer, (0, 0))
        return plant_shadows

    def _add_ground_details(self, image: pygame.Surface) -> None:
        self._add_centre_lines(image)
        palette = self.sprites.palette
        rng = np.random.default_rng((self.world.seed, 3))
        density = {Terrain.GRASS: 9, Terrain.BUSH: 7, Terrain.SPARSE_FOREST: 5, Terrain.ROCK: 2}
        details = []
        for (row, col), value in np.ndenumerate(self.world.terrain):
            for _ in range(round(density.get(value, 0) * palette.tuft_density)):
                sprite = self.sprites.tufts[rng.integers(len(self.sprites.tufts))]
                details.append((sprite, col + rng.random(), row + rng.random()))
            if value == Terrain.GRASS and rng.random() < palette.flower_chance:  # small groups of one flower type
                flower = self.sprites.flowers[rng.integers(len(self.sprites.flowers))]
                cx, cy = col + rng.random(), row + rng.random()
                details += [(flower, cx + dx, cy + dy) for dx, dy in rng.normal(0, 0.2, (rng.integers(3, 9), 2))]

        if not details:
            return
        x = np.array([d[1] for d in details], dtype=np.float32)
        y = np.array([d[2] for d in details], dtype=np.float32)
        samples = 8
        # Flower groups may reach slightly past the map border, hence the clipping.
        column = np.clip(x * samples, 0, self.world.cols * samples - 1).astype(int)
        line = np.clip(y * samples, 0, self.world.rows * samples - 1).astype(int)
        near_road, near_water = (distance_field(paths, self.world.cols, self.world.rows, samples)[line, column]
                                 for paths in (self.world.roads, self.world.rivers))
        free = (near_road < -0.25) & (near_water < -0.5)
        image.blits([(sprite, (int(dx * PX) - sprite.get_width() // 2, int(dy * PX) - sprite.get_height() // 2))
                     for (sprite, dx, dy), ok in zip(details, free) if ok], False)

    def _add_centre_lines(self, image: pygame.Surface) -> None:
        """Dashed lines; every dash follows the curve of its road."""
        for road in self.world.roads:
            others = tuple(other for other in self.world.roads if other is not road)
            junction = union_distance(others, *road.points.T) > -0.15  # no markings inside junctions
            points = road.points * PX
            for start in range(0, len(points) - 3, 6):
                if junction[start:start + 4].any():
                    continue
                curve = points[start:start + 4]
                direction = np.gradient(curve, axis=0)
                direction /= np.hypot(*direction.T)[:, None]
                side = np.column_stack((-direction[:, 1], direction[:, 0])) * 1.6
                outline = np.vstack((curve + side, (curve - side)[::-1])).tolist()
                pygame.draw.polygon(image, (232, 200, 116), outline)
                pygame.draw.aalines(image, (232, 200, 116), True, outline)

    @staticmethod
    def _add_bridge(image: pygame.Surface, bridge: Bridge) -> None:
        (ax, ay), (bx, by) = bridge
        deck = paint_bridge(math.hypot(bx - ax, by - ay) * PX, 1.5 * PX)
        deck = pygame.transform.rotozoom(deck, -math.degrees(math.atan2(by - ay, bx - ax)), 1.0)
        centre = pygame.Vector2((ax + bx) / 2, (ay + by) / 2) * PX
        # The shadow falls sideways onto the water, never along the road.
        direction = pygame.Vector2(bx - ax, by - ay).normalize()
        side = direction.rotate(90) if direction.rotate(90).dot((1, 1)) > 0 else direction.rotate(-90)
        shadow = soft_shadow(pygame.transform.smoothscale_by(deck, 0.86), 130, 6)
        image.blit(shadow, shadow.get_rect(center=centre + side * 26))
        image.blit(deck, deck.get_rect(center=centre))

    def _scene_objects(self, houses) -> list[SceneObject]:
        """All objects from top to bottom, so that nearer ones are drawn over farther ones."""
        sprites = self.sprites
        items = [SceneObject(sprites.trees[t.kind, t.size, t.variant], t.x, t.y, "tree", t) for t in self.world.trees]
        items += [SceneObject(sprites.bushes[b.size, b.variant], b.x, b.y, "bush", b) for b in self.world.bushes]
        items += [SceneObject(sprites.rocks[r.size, r.variant], r.x, r.y, "rock", r) for r in self.world.rocks]
        items += [SceneObject(sprite, house.col + house.cols / 2, house.row + house.rows / 2, "house", house=i)
                  for i, (house, sprite) in enumerate(houses)]
        return sorted(items, key=lambda item: (item.y, item.x))

    # --- Drawing one frame ------------------------------------------------------
    def draw(self, screen: pygame.Surface, camera: Camera, time: float, show_grid: bool,
             hovered: tuple[int, int] | None, selected: tuple[int, int] | None,
             simulation: FireSimulation | None = None, paused: bool = False) -> None:
        area = pygame.Rect(camera.viewport)
        screen.set_clip(area)
        start = perf_counter()
        if simulation:
            self._follow_fire(camera, simulation, paused)
        landscape_ms = (perf_counter() - start) * 1000
        self._draw_view(screen, camera, area, time)
        for river in self.water:
            river.draw(screen, camera, time)
        if simulation:
            self.effects.draw(screen, camera, landscape_ms)
        if show_grid:
            self._draw_grid(screen, camera, area)
        if hovered and hovered != selected:
            self._draw_cell_frame(screen, camera, hovered, config.TEXT, 110)
        if selected:
            self._draw_cell_frame(screen, camera, selected, config.PRIMARY, 255)
        screen.set_clip(None)

    def _follow_fire(self, camera: Camera, simulation: FireSimulation, paused: bool) -> None:
        """Let the map burn where the simulation says so."""
        changed, reset = self.landscape.update(simulation, _visible_cells(camera), paused)
        if reset:
            if self._exact and self._exact_scale == camera.scale:
                self._scale_whole_map(camera)
            else:
                self._exact_scale = 0.0
                self._view_key = None
            return
        if not changed:
            self.landscape.catch_up()
            return
        if self._view is not self._exact:
            self._exact_scale = 0.0  # not in use and now outdated
        # The view is a scaled copy of the map: only its changed parts are scaled again.
        if self._view_key == (camera.scale, camera.x, camera.y, camera.viewport):
            cell, part = self._view_source
            source = self.levels[cell].subsurface(part)
            for cells in changed:
                area = pygame.Rect(cells.left * cell, cells.top * cell, cells.width * cell, cells.height * cell)
                if area.colliderect(part):
                    self.landscape.bring_up_to_date(cell, cells)
                    rescale_part(source, self._view, area.move(-part.left, -part.top))
        elif self._exact_scale:
            cell, _ = self._level_for(self._exact_scale)
            for cells in changed:
                self.landscape.bring_up_to_date(cell, cells)
                rescale_part(self.levels[cell], self._exact, pygame.Rect(cells.left * cell, cells.top * cell,
                                                                         cells.width * cell, cells.height * cell))

    def _draw_view(self, screen: pygame.Surface, camera: Camera, area: pygame.Rect, time: float) -> None:
        """Copy the visible part of the world. It is rescaled only when the camera moved."""
        key = (camera.scale, camera.x, camera.y, camera.viewport)
        if key != self._view_key:
            self._view_key = key
            self._last_move = time
            if camera.scale == self._exact_scale:
                self._show_exact(camera)
            else:
                self._scale_visible_part(camera, area)
        elif camera.scale != self._exact_scale and time - self._last_move > 0.15 \
                and self.world.cols * self.world.rows * camera.scale**2 <= EXACT_COPY_LIMIT:
            self._scale_whole_map(camera)

        if not pygame.Rect(self._view_position, self._view.get_size()).contains(area):
            screen.fill(config.BACKGROUND, area)
        screen.blit(self._view, self._view_position)

    def _scale_whole_map(self, camera: Camera) -> None:
        """The zoom has settled: scale the whole map once, so panning needs no scaling at all."""
        size = _round((self.world.cols * camera.scale, self.world.rows * camera.scale))
        cell, image = self._level_for(camera.scale)
        self.landscape.bring_up_to_date(cell)
        self._exact = pygame.transform.smoothscale(image, size)
        self._exact_scale = camera.scale
        self._show_exact(camera)

    def _show_exact(self, camera: Camera) -> None:
        cell, image = self._level_for(camera.scale)
        self._view, self._view_position = self._exact, _round(camera.world_to_screen(0, 0))
        self._view_source = cell, image.get_rect()

    def _level_for(self, scale: float) -> tuple[int, pygame.Surface]:
        """Smallest stored copy that still has at least the wanted resolution."""
        cell = min((c for c in LEVELS if c >= scale), default=PX)
        return cell, self.levels[cell]

    def _scale_visible_part(self, camera: Camera, area: pygame.Rect) -> None:
        cell, image = self._level_for(camera.scale)
        left, top = camera.screen_to_world(*area.topleft)
        right, bottom = camera.screen_to_world(*area.bottomright)
        x0, y0 = max(0, math.floor(left * cell)), max(0, math.floor(top * cell))
        x1 = min(image.get_width(), math.ceil(right * cell) + 1)
        y1 = min(image.get_height(), math.ceil(bottom * cell) + 1)
        ratio = camera.scale / cell
        self.landscape.bring_up_to_date(cell, _visible_cells(camera).inflate(2, 2))
        self._view_source = cell, pygame.Rect(x0, y0, x1 - x0, y1 - y0)
        part = image.subsurface(self._view_source[1])
        self._view = pygame.transform.smoothscale(part, _round((part.get_width() * ratio, part.get_height() * ratio)))
        self._view_position = _round(camera.world_to_screen(x0 / cell, y0 / cell))

    def _draw_grid(self, screen: pygame.Surface, camera: Camera, area: pygame.Rect) -> None:
        key = (camera.scale, camera.x, camera.y, camera.viewport)
        if key != self._grid_key:
            self._grid_key = key
            self._grid = blank(*area.size)
            x0, y0 = camera.world_to_screen(0, 0)
            x1, y1 = camera.world_to_screen(camera.cols, camera.rows)
            for col in range(camera.cols + 1):
                x = round(x0 + col * camera.scale) - area.left
                alpha = 120 if col % 10 == 0 else 58
                pygame.draw.line(self._grid, (12, 24, 28, alpha), (x, y0 - area.top), (x, y1 - area.top))
            for row in range(camera.rows + 1):
                y = round(y0 + row * camera.scale) - area.top
                alpha = 120 if row % 10 == 0 else 58
                pygame.draw.line(self._grid, (12, 24, 28, alpha), (x0 - area.left, y), (x1 - area.left, y))
        screen.blit(self._grid, area)

    @staticmethod
    def _draw_cell_frame(screen: pygame.Surface, camera: Camera, cell: tuple[int, int], color, alpha: int) -> None:
        x, y = camera.world_to_screen(*cell)
        size = max(6, round(camera.scale))
        frame = blank(size + 6, size + 6)
        width = 2 if size < 40 else 3
        # Order matters: drawing on a transparent surface replaces pixels.
        pygame.draw.rect(frame, (*color, alpha // 8), (2, 2, size + 2, size + 2), border_radius=4)
        pygame.draw.rect(frame, (8, 16, 18, alpha // 2), (1, 1, size + 4, size + 4), width + 2, border_radius=5)
        pygame.draw.rect(frame, (*color, alpha), (2, 2, size + 2, size + 2), width, border_radius=4)
        screen.blit(frame, (round(x) - 3, round(y) - 3))

    def thumbnail(self, cell: tuple[int, int], size: int) -> pygame.Surface:
        """Close-up of a cell and its surroundings for the information panel."""
        span = int(2.4 * PX)
        area = pygame.Rect(0, 0, span, span)
        area.center = (int((cell[0] + 0.5) * PX), int((cell[1] + 0.5) * PX))
        area.clamp_ip(self.levels[PX].get_rect())
        return pygame.transform.smoothscale(self.levels[PX].subsurface(area), (size, size))


def _visible_cells(camera: Camera) -> pygame.Rect:
    left, top, width, height = camera.viewport
    x0, y0 = (math.floor(v) for v in camera.screen_to_world(left, top))
    x1, y1 = (math.ceil(v) for v in camera.screen_to_world(left + width, top + height))
    return pygame.Rect(x0, y0, x1 - x0, y1 - y0)


def _round(point: tuple[float, float]) -> tuple[int, int]:
    return round(point[0]), round(point[1])
