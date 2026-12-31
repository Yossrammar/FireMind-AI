"""Pictures for the map editor: the cards of the terrain palette and the preview below the mouse.

Both are cut out of a small sample world that is painted exactly like a real map.
"""

from functools import lru_cache

import pygame

from firemind.camera import Camera
from firemind.config import BACKGROUND, PRIMARY, PROTECTED, WARNING
from firemind.config import WORLD_CELL_PX as PX
from firemind.rendering.map_painter import paint_healthy_map
from firemind.rendering.sprites import paint_house, sprite_library
from firemind.utils.drawing import blank
from firemind.world.environment import Environment
from firemind.world.sample import create_sample, patch_centre
from firemind.world.terrain import Terrain
from firemind.world.world_map import House

PATCH_HEIGHT = 2.3  # visible part of a patch in a card, in cells
PREVIEW_ALPHA = 175
# Part of the patch that is shown in one cell of the preview; a house is larger than a cell.
PREVIEW_CELLS = {Terrain.BUILDING: 2.6}


class EditorArt:
    def __init__(self, environment: Environment):
        self._sample = paint_healthy_map(create_sample(environment), sprite_library(environment))
        self._previews: dict[Terrain, pygame.Surface] = {}  # kept until the zoom changes
        self._preview_size = 0

    def _cut(self, terrain: Terrain, cols: float, rows: float) -> pygame.Surface:
        area = pygame.Rect(0, 0, round(cols * PX), round(rows * PX))
        area.center = [round(v * PX) for v in patch_centre(terrain)]
        return self._sample.subsurface(area.clip(self._sample.get_rect()))

    def picture(self, terrain: Terrain, size: tuple[int, int], radius: int = 5) -> pygame.Surface:
        """Picture of a terrain with rounded corners."""
        width, height = size
        image = pygame.transform.smoothscale(self._cut(terrain, PATCH_HEIGHT * width / height, PATCH_HEIGHT), size)
        result = blank(width, height)
        pygame.draw.rect(result, (255, 255, 255, 255), result.get_rect(), border_radius=radius)
        result.blit(image, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        return result

    def draw_preview(self, screen: pygame.Surface, camera: Camera, cells: dict[tuple[int, int], Terrain]) -> None:
        """Show translucent terrain in single cells."""
        size = round(camera.scale) - 3
        if size < 2:
            return
        if self._preview_size != size:
            self._preview_size, self._previews = size, {}
        view = pygame.Rect(camera.viewport)
        screen.set_clip(view)
        for cell, terrain in cells.items():
            x, y = camera.world_to_screen(*cell)
            place = pygame.Rect(round(x) + 2, round(y) + 2, size, size)
            if place.colliderect(view):
                screen.blit(self._preview(terrain, size), place)
        screen.set_clip(None)

    def _preview(self, terrain: Terrain, size: int) -> pygame.Surface:
        if terrain not in self._previews:
            span = PREVIEW_CELLS.get(terrain, 1.2)
            image = pygame.transform.smoothscale(self._cut(terrain, span, span), (size, size)).convert()
            image.set_alpha(PREVIEW_ALPHA)
            self._previews[terrain] = image
        return self._previews[terrain]


@lru_cache(maxsize=16)
def _house_picture(house: House, size: tuple[int, int]) -> pygame.Surface:
    image = pygame.transform.smoothscale(paint_house(house), size)
    image.fill((255, 255, 255, 190), special_flags=pygame.BLEND_RGBA_MULT)
    return image


def draw_planned_house(screen: pygame.Surface, camera: Camera, house: House) -> None:
    """A translucent picture of the house that a click would build."""
    x0, y0 = (round(v) for v in camera.world_to_screen(house.col, house.row))
    x1, y1 = (round(v) for v in camera.world_to_screen(house.col + house.cols, house.row + house.rows))
    screen.set_clip(pygame.Rect(camera.viewport))
    screen.blit(_house_picture(house, (max(1, x1 - x0), max(1, y1 - y0))), (x0, y0))
    screen.set_clip(None)


def draw_protected(screen: pygame.Surface, camera: Camera, cells: list[tuple[int, int]]) -> None:
    """Red, crossed out cells: the brush skips them."""
    screen.set_clip(pygame.Rect(camera.viewport))
    for cell in cells:
        x0, y0 = (round(v) for v in camera.world_to_screen(*cell))
        x1, y1 = (round(v) for v in camera.world_to_screen(cell[0] + 1, cell[1] + 1))
        mark = blank(max(1, x1 - x0 - 1), max(1, y1 - y0 - 1))
        width, height = mark.get_size()
        mark.fill((*PROTECTED, 90))
        line, inset = max(2, round(camera.scale / 20)), width // 4
        for start, end in (((inset, inset), (width - 1 - inset, height - 1 - inset)),
                           ((width - 1 - inset, inset), (inset, height - 1 - inset))):
            pygame.draw.line(mark, (*PROTECTED, 235), start, end, line)
        screen.blit(mark, (x0 + 1, y0 + 1))
    screen.set_clip(None)


def draw_brush_outline(screen: pygame.Surface, camera: Camera, cells: list[tuple[int, int]], removes: bool = False) -> None:
    """A line around all cells below the brush, following their real borders."""
    inside = set(cells)
    edges = []
    for col, row in cells:
        for dx, dy, start, end in ((-1, 0, (0, 0), (0, 1)), (1, 0, (1, 0), (1, 1)), (0, -1, (0, 0), (1, 0)), (0, 1, (0, 1), (1, 1))):
            if (col + dx, row + dy) not in inside:
                edges.append([[round(v) for v in camera.world_to_screen(col + x, row + y)] for x, y in (start, end)])
    screen.set_clip(pygame.Rect(camera.viewport))
    for color, width in ((BACKGROUND, 4), (WARNING if removes else PRIMARY, 2)):  # the dark line below keeps it visible on bright ground
        for start, end in edges:
            pygame.draw.line(screen, color, start, end, width)
    screen.set_clip(None)


@lru_cache(maxsize=None)
def editor_art(environment: Environment) -> EditorArt:
    """Painted once while the first map of an environment is loaded, and then kept."""
    return EditorArt(environment)
