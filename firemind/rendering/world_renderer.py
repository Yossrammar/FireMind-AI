"""Draws the map. All static artwork is painted once into one large image.

Layers, bottom to top:
    cached:     ground -> soft shadows -> road markings, tufts -> bridge -> props and houses
                (painted by map_painter.py; burned_landscape.py repaints the parts that the fire has changed)
    per frame:  scaled view -> animated water -> animated fire -> grid -> hover and selection
"""

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from time import perf_counter

import numpy as np
import pygame

from firemind import config
from firemind.camera import Camera
from firemind.rendering.burned_landscape import BurnedLandscape, grown
from firemind.rendering.fire_effects import FireEffects
from firemind.rendering.fire_sprites import prepare_fire_sprites
from firemind.rendering.map_painter import EDIT_REACH, MapPainter, finish, pixels, window
from firemind.rendering.scaling import rescale_part
from firemind.rendering.sprites import SpriteLibrary
from firemind.rendering.water import PaintedWaterAnimation, WaterAnimation
from firemind.simulation.engine import FireSimulation
from firemind.utils.drawing import blank
from firemind.world.terrain import Terrain
from firemind.world.world_map import Cell, Content, House, Prop, WorldMap, props_by_cell

# The world image is also stored in smaller copies. Shrinking a copy that is
# already close to the wanted zoom is faster and looks better.
LEVELS = (64, 48, 32, 24, 16)
PX = config.WORLD_CELL_PX
EDIT_AREA = 4, 3        # cells (columns, rows) that are painted at most in one frame after an edit (about 8 ms)
SMALL_EDIT_AREA = 3, 2  # the same in a frame that also had to change the map (about 5 ms)
SHORT_WORK_MS, LONG_WORK_MS = 0.7, 2.5  # so much other work makes the area smaller, or leaves no time for painting
LARGE_EDIT_AREA = 10, 8  # the same behind the loading screen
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
        self.painter = MapPainter(world, sprites)
        self.landscape = BurnedLandscape(self.painter)
        self._outdated = np.zeros(world.terrain.shape, dtype=bool)  # edited cells and neighbours, not yet painted again
        self._edited = np.zeros_like(self._outdated)   # unconfirmed edits: cells that differ from the healthy map
        self._pending = np.zeros_like(self._outdated)  # edited or erased cells that still look as before
        self._new_paths = np.zeros_like(self._outdated)  # unconfirmed edits: footpaths of other houses
        self._work_ms = 0.0  # time that the present frame has already spent on edits
        self._map_replaced = False  # the whole picture has to be scaled again
        self.edited_cells: set[Cell] = set()  # confirmed edits: cells that may differ from the generated map
        self._grid: pygame.Surface | None = None
        self._grid_key = None

    # --- Building the cached image -------------------------------------------
    def build(self) -> Iterator[tuple[float, str]]:
        """Paint the world step by step, yielding (progress, description).

        Being a generator, it lets the window stay responsive between steps.
        """
        yield 0.05, "Preparing textures"
        fields: dict[str, np.ndarray] = {}
        image = yield from self.painter.paint(fields=fields)
        yield 0.70, "Preparing scorched earth"
        for _ in self.landscape.prepare_ground(fields):
            yield 0.72, "Preparing scorched earth"
        fields.clear()  # large arrays that are not needed any more
        self.painter.ground.forget_whole_fields()
        yield 0.75, "Planting trees"
        base = image.copy()  # the map without objects; burned areas are painted on it
        self.painter.draw_objects(image)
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
        self.landscape.prepare_objects(base, originals)
        self.levels = self.landscape.levels
        self.water = [WaterAnimation(self.world, i) for i in range(len(self.world.rivers))]
        self.painted_water = PaintedWaterAnimation(self.world)
        self._filled_water: np.ndarray | None = None
        self._water_version = -1
        self._follow_water()
        yield 1.0, "Ready"

    # --- Editing -----------------------------------------------------------------
    def edit_cell(self, cell: Cell, terrain: Terrain, plants: Iterable[Prop], is_original: bool = False) -> None:
        """Give a cell another content. The next frames paint its surroundings again.

        `is_original`: the edits of this cell were erased, it is as in the last confirmed map.
        """
        self._begin_edit()
        self._edited[cell[1], cell[0]] = not is_original
        self._change_cell(cell, terrain, plants)

    def edit_houses(self, houses: Sequence[House], confirmed: Sequence[House]) -> None:
        """Show other houses. `confirmed` are those of the last confirmed map. The cells below the houses are
        edited separately."""
        if tuple(houses) == self.painter.house_list:
            return
        self._begin_edit()
        paths = self.painter.set_houses(houses)
        self._new_paths = np.zeros_like(paths) if tuple(houses) == tuple(confirmed) else self._new_paths | paths
        self._outdated |= paths
        self.painter.changed_borders |= paths

    def change_cells(self, contents: Mapping[Cell, Content]) -> None:
        """Change the confirmed map itself, even during a fire. Used for firebreaks."""
        for cell, content in contents.items():
            self._change_cell(cell, *content)
        self.landscape.note_changes(contents)
        self.edited_cells.update(contents)
        self.effects.set_terrain(self.painter.terrain)

    def _begin_edit(self) -> None:
        if not self.landscape.is_edited:
            while self._outdated.any():  # firebreaks belong to the confirmed map, so they have to be finished first
                self._paint_edits(self.painter.whole)
                self._map_replaced = True
            self.landscape.begin_edit()

    def _change_cell(self, cell: Cell, terrain: Terrain, plants: Iterable[Prop]) -> None:
        self._pending[cell[1], cell[0]] = True
        self.painter.set_cell(cell, terrain, plants)
        self._outdated[window(pygame.Rect(cell, (1, 1)).inflate(2 * EDIT_REACH, 2 * EDIT_REACH).clip(self.painter.whole))] = True

    def _paint_edits(self, visible: pygame.Rect, limit: tuple[int, int] = EDIT_AREA) -> list[pygame.Rect]:
        """Paint a limited part of the outdated cells, visible ones first. Returns the renewed area in cells."""
        if not self._outdated.any():
            return []
        near_edits = grown(self._edited, EDIT_REACH) | self._new_paths
        erased = self._outdated & ~near_edits & self.landscape.is_edited
        renewed = []
        self._follow_water()
        if erased.any():  # nothing has to be painted there: the original picture still exists
            self._outdated &= near_edits
            renewed = self.landscape.show_original(erased, near_edits | self._outdated)
        if self._outdated.any():
            renewed.append(self._paint_edited_part(visible, limit))
        self._pending &= self._outdated
        return renewed

    def note_work(self, milliseconds: float) -> None:
        """An edit has taken time: the next frame paints less, or nothing at all (see pending_cells())."""
        self._work_ms += milliseconds

    def _paint_edited_part(self, visible: pygame.Rect, limit: tuple[int, int]) -> pygame.Rect:
        shown = visible.clip(self.painter.whole)
        area = shown if shown and self._outdated[window(shown)].any() else self.painter.whole
        rows, cols = np.nonzero(self._outdated[window(area)])
        near = (rows < rows[0] + limit[1]) & (cols >= cols[0]) & (cols < cols[0] + limit[0])
        rows, cols = rows[near] + area.top, cols[near] + area.left
        left, top = int(cols.min()), int(rows.min())
        cells = pygame.Rect(left, top, int(cols.max()) + 1 - left, int(rows.max()) + 1 - top)
        image = finish(self.painter.paint(cells))
        self.painter.draw_objects(image, cells)
        if self.landscape.is_edited:
            self.landscape.show_edit(cells, image)
        else:
            self.landscape.show_change(cells, image)
        self._outdated[window(cells)] = False
        return cells

    def pending_cells(self) -> list[Cell]:
        """Edited cells that are not visible in the picture yet, because they wait for one of the next frames."""
        return [(col, row) for row, col in np.argwhere(self._pending).tolist()]

    def _follow_water(self) -> None:
        """Ripples belong to the water that is visible now."""
        self.painter.update_shapes()
        ground, terrain = self.painter.ground, self.painter.terrain
        if ground.water_version != self._water_version:
            self._water_version = ground.water_version
            self.painted_water.set_water(ground.painted_water(terrain), ground.water_at)
            filled = ground.filled_water(terrain)
            self._filled_water = filled if filled.any() else None

    def cancel_edits(self, originals: Mapping[Cell, Content], houses: Sequence[House] | None = None) -> None:
        """Return to the last confirmed map. `originals` describes the edited cells as they were before."""
        if houses is not None:
            self.painter.set_houses(houses)
        for cell, (terrain, plants) in originals.items():
            self.painter.set_cell(cell, terrain, plants)
        for marks in (self._outdated, self._edited, self._pending, self._new_paths, self.painter.changed_borders):
            marks[:] = False
        self._follow_water()
        self.show_healthy_map()

    def keep_edits(self, edited: Iterable[Cell]) -> None:
        """The edited map becomes the healthy map for the next fire."""
        while self._outdated.any():
            self._paint_edits(self.painter.whole)
            self._map_replaced = True
        self.landscape.keep_edits(edited)
        self._edited[:] = self._new_paths[:] = False
        self.edited_cells.update(edited)
        self.effects.set_terrain(self.painter.terrain)

    def restore_generated_map(self, world: WorldMap) -> Iterator[float]:
        """Undo all confirmed edits. `world` is the generated map. Generator: paints a small part per step and
        yields the progress."""
        self.show_healthy_map()
        props = props_by_cell(world)
        contents = {cell: (world.terrain_at(*cell), props.get(cell, ())) for cell in self.edited_cells}
        yield from self.replace_contents(contents, world.houses)
        self.edited_cells = set()

    def replace_contents(self, contents: Mapping[Cell, Content], houses: Sequence[House]) -> Iterator[float]:
        """Give many cells and all houses a new content behind the loading screen, for example that of a saved
        scenario. Generator: paints a small part per step and yields the progress."""
        self.edit_houses(houses, confirmed=self.painter.house_list)  # so that changed footpaths are painted, too
        for cell, content in contents.items():
            self.edit_cell(cell, *content)
        total = np.count_nonzero(self._outdated)
        while self._outdated.any():
            self._paint_edits(self.painter.whole, LARGE_EDIT_AREA)
            self._map_replaced = True
            yield 1 - np.count_nonzero(self._outdated) / total
        self.keep_edits(contents)

    def show_healthy_map(self) -> None:
        """Remove at once everything the fire or unconfirmed edits have painted."""
        if self.landscape.restore():
            self._map_replaced = True

    # --- Drawing one frame ------------------------------------------------------
    def draw(self, screen: pygame.Surface, camera: Camera, time: float, show_grid: bool,
             hovered: tuple[int, int] | None, selected: tuple[int, int] | None,
             simulation: FireSimulation | None = None, paused: bool = False,
             hover_outline: tuple = (config.TEXT, 110)) -> None:
        area = pygame.Rect(camera.viewport)
        screen.set_clip(area)
        start = perf_counter()
        if simulation:
            self._follow_fire(camera, simulation, paused)
        landscape_ms = (perf_counter() - start) * 1000
        self._draw_view(screen, camera, area, time)
        for river in self.water:
            river.draw(screen, camera, time, self._filled_water)
        self.painted_water.draw(screen, camera, time)
        if simulation:
            self.effects.draw(screen, camera, landscape_ms)
        if show_grid:
            self._draw_grid(screen, camera, area)
        if hovered and hovered != selected:
            self._draw_cell_frame(screen, camera, hovered, *hover_outline)
        if selected:
            self._draw_cell_frame(screen, camera, selected, config.PRIMARY, 255)
        screen.set_clip(None)

    def _follow_fire(self, camera: Camera, simulation: FireSimulation, paused: bool) -> None:
        """Let the map burn where the simulation says so."""
        work, self._work_ms = self._work_ms, 0.0
        changed, reset = self.landscape.update(simulation, _visible_cells(camera), paused)
        if work <= LONG_WORK_MS:
            changed = changed + self._paint_edits(_visible_cells(camera), SMALL_EDIT_AREA if work > SHORT_WORK_MS else EDIT_AREA)
        if reset or self._map_replaced:
            self._map_replaced = False
            if self._exact and self._exact_scale == camera.scale:
                self._scale_whole_map(camera)
            else:
                self._exact_scale = 0.0
                self._view_key = None
            return
        if not changed:
            if work <= SHORT_WORK_MS:
                self.landscape.catch_up()
            return
        if self._view is not self._exact:
            self._exact_scale = 0.0  # not in use and now outdated
        # The view is a scaled copy of the map: only its changed parts are scaled again.
        if self._view_key == (camera.scale, camera.x, camera.y, camera.viewport):
            cell, part = self._view_source
            source = self.levels[cell].subsurface(part)
            for cells in changed:
                area = pixels(cells, cell)
                if area.colliderect(part):
                    self.landscape.bring_up_to_date(cell, cells)
                    rescale_part(source, self._view, area.move(-part.left, -part.top))
        elif self._exact_scale:
            cell, _ = self._level_for(self._exact_scale)
            for cells in changed:
                self.landscape.bring_up_to_date(cell, cells)
                rescale_part(self.levels[cell], self._exact, pixels(cells, cell))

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
