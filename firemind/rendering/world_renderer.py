"""Draws the map. All static artwork is painted once into one large image.

Layers, bottom to top:
    cached:     ground -> soft shadows -> road markings, tufts -> bridge -> props and houses
    per frame:  scaled view -> animated water -> grid -> hover and selection
"""

import math
from collections.abc import Iterator

import numpy as np
import pygame

from firemind import config
from firemind.camera import Camera
from firemind.rendering.ground import paint_ground
from firemind.rendering.sprites import SpriteLibrary, paint_bridge, paint_house, soft_shadow
from firemind.rendering.water import WaterAnimation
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
        self._view_key = None
        self._last_move = 0.0
        self._exact: pygame.Surface | None = None  # whole map at the current zoom
        self._exact_scale = 0.0
        self._grid: pygame.Surface | None = None
        self._grid_key = None

    # --- Building the cached image -------------------------------------------
    def build(self) -> Iterator[tuple[float, str]]:
        """Paint the world step by step, yielding (progress, description).

        Being a generator, it lets the window stay responsive between steps.
        """
        yield 0.05, "Preparing textures"
        ground = yield from paint_ground(self.world)
        yield 0.50, "Casting shadows"
        houses = [(house, paint_house(house)) for house in self.world.houses]
        self._add_shadows(ground, houses)
        yield 0.60, "Adding road and meadow details"
        size = (self.world.cols * PX, self.world.rows * PX)
        image = pygame.transform.smoothscale(ground.convert(), size)
        self._add_ground_details(image)
        for bridge in self.world.bridges:
            self._add_bridge(image, bridge)
        yield 0.75, "Planting trees"
        self._add_props(image, houses)
        yield 0.90, "Preparing zoom levels"
        for cell in LEVELS:
            target = (self.world.cols * cell, self.world.rows * cell)
            self.levels[cell] = image if cell == PX else pygame.transform.smoothscale(image, target)
        self.water = [WaterAnimation(self.world, i) for i in range(len(self.world.rivers))]
        yield 1.0, "Ready"

    def _add_shadows(self, ground: pygame.Surface, houses) -> None:
        """Collect all shadows in one layer. Taking the maximum instead of adding
        keeps overlapping shadows from turning black."""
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
        for rock in self.world.rocks:
            cast(self.sprites.rocks[rock.size, rock.variant], rock.x, rock.y, 0.10, 125)
        for house, sprite in houses:
            for offset in (0.12, 0.26, 0.40):  # a stretched shadow makes the house look tall
                cast(sprite, house.col + house.cols / 2, house.row + house.rows / 2, offset, 135)
        ground.blit(layer, (0, 0))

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

    def _add_props(self, image: pygame.Surface, houses) -> None:
        """Draw from top to bottom so that nearer objects overlap farther ones."""
        items = [(tree.y, tree.x, self.sprites.trees[tree.kind, tree.size, tree.variant]) for tree in self.world.trees]
        items += [(bush.y, bush.x, self.sprites.bushes[bush.size, bush.variant]) for bush in self.world.bushes]
        items += [(rock.y, rock.x, self.sprites.rocks[rock.size, rock.variant]) for rock in self.world.rocks]
        items += [(house.row + house.rows / 2, house.col + house.cols / 2, sprite) for house, sprite in houses]
        items.sort(key=lambda item: item[:2])
        image.blits([(sprite, (round(x * PX - sprite.get_width() / 2), round(y * PX - sprite.get_height() / 2)))
                     for y, x, sprite in items], False)

    # --- Drawing one frame ------------------------------------------------------
    def draw(self, screen: pygame.Surface, camera: Camera, time: float, show_grid: bool,
             hovered: tuple[int, int] | None, selected: tuple[int, int] | None) -> None:
        area = pygame.Rect(camera.viewport)
        screen.set_clip(area)
        self._draw_view(screen, camera, area, time)
        for river in self.water:
            river.draw(screen, camera, time)
        if show_grid:
            self._draw_grid(screen, camera, area)
        if hovered and hovered != selected:
            self._draw_cell_frame(screen, camera, hovered, config.TEXT, 110)
        if selected:
            self._draw_cell_frame(screen, camera, selected, config.PRIMARY, 255)
        screen.set_clip(None)

    def _draw_view(self, screen: pygame.Surface, camera: Camera, area: pygame.Rect, time: float) -> None:
        """Copy the visible part of the world. It is rescaled only when the camera moved."""
        key = (camera.scale, camera.x, camera.y, camera.viewport)
        if key != self._view_key:
            self._view_key = key
            self._last_move = time
            if camera.scale == self._exact_scale:
                self._view, self._view_position = self._exact, _round(camera.world_to_screen(0, 0))
            else:
                self._scale_visible_part(camera, area)
        elif camera.scale != self._exact_scale and time - self._last_move > 0.15 \
                and self.world.cols * self.world.rows * camera.scale**2 <= EXACT_COPY_LIMIT:
            # The zoom has settled: scale the whole map once, so panning needs no scaling at all.
            size = _round((self.world.cols * camera.scale, self.world.rows * camera.scale))
            self._exact = pygame.transform.smoothscale(self._level_for(camera.scale)[1], size)
            self._exact_scale = camera.scale
            self._view, self._view_position = self._exact, _round(camera.world_to_screen(0, 0))

        if not pygame.Rect(self._view_position, self._view.get_size()).contains(area):
            screen.fill(config.BACKGROUND, area)
        screen.blit(self._view, self._view_position)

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
        part = image.subsurface((x0, y0, x1 - x0, y1 - y0))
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


def _round(point: tuple[float, float]) -> tuple[int, int]:
    return round(point[0]), round(point[1])
