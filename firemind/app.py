"""Application window and main loop.

Every frame has three separate steps:
    handle_events -> update(dt) -> render
`render` only reads data. The fire simulation runs inside `update` with its own
fixed time step, independent of the frame rate (see simulation/runner.py).
"""

import os
from collections.abc import Iterator

import pygame

from firemind import config
from firemind.camera import Camera
from firemind.rendering.sprites import sprite_library
from firemind.rendering.world_renderer import WorldRenderer
from firemind.state import AppState
from firemind.ui.icons import icon
from firemind.ui.interface import Interface
from firemind.ui.map_dialog import MapDialog
from firemind.utils.sdl import copy_to_clipboard, set_minimum_window_size
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapGenerationError, random_seed
from firemind.world.world_map import WorldMap

DRAG_THRESHOLD = 5     # pixels the mouse must move before a click becomes a drag
MESSAGE_SECONDS = 3.0  # how long a confirmation stays in the status bar


class App:
    def __init__(self, seed: int | None = None):
        # Ask Windows for real pixels so the picture stays sharp on scaled displays.
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(config.APP_NAME)
        pygame.display.set_icon(icon("logo", 64))
        self.is_fullscreen = False
        self.window_size = self._default_window_size()
        self._open_window()

        self.state: AppState | None = None         # None until the first map is ready
        self.renderer: WorldRenderer | None = None
        self.camera = Camera(config.MAP_COLS, config.MAP_ROWS)
        self.interface = Interface(self, sprite_library(MapConfig().environment))
        self.dialog = MapDialog(self.generate_map)
        self._apply_size()

        self.clock = pygame.time.Clock()
        self.fps = 0.0
        self.time = 0.0
        self.running = True
        self.mouse = (-1, -1)
        self.hovered_cell: tuple[int, int] | None = None
        self.progress: tuple[float, str] | None = None
        self._builder: Iterator[tuple[float, str]] | None = None
        self._message = ""
        self._message_time = 0.0
        self._drag_start: tuple[int, int] | None = None
        self._dragging = False
        self._start_building(random_seed() if seed is None else seed, MapConfig())

    # --- Window -------------------------------------------------------------------
    @staticmethod
    def _default_window_size() -> tuple[int, int]:
        desktop = pygame.display.get_desktop_sizes()[0]
        return tuple(max(config.MIN_WINDOW[i], min(config.PREFERRED_WINDOW[i], int(desktop[i] * config.SCREEN_FRACTION)))
                     for i in range(2))

    def _open_window(self) -> None:
        if self.is_fullscreen:
            self.screen = pygame.display.set_mode(pygame.display.get_desktop_sizes()[0], pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
            set_minimum_window_size(*config.MIN_WINDOW)

    def _apply_size(self) -> None:
        self.interface.resize(*self.screen.get_size())
        self.dialog.resize(*self.screen.get_size())
        self.camera.set_viewport(tuple(self.interface.layout.viewport))

    # --- Actions (used by buttons and keys) ---------------------------------------
    def open_map_dialog(self) -> None:
        """Open the settings, starting from those of the current map."""
        if self._builder is None and self.state:
            self._cancel_drag()
            self.interface.release()
            self.dialog.open(self.state.world.config)

    def generate_map(self, seed: int | None, config: MapConfig) -> None:
        """Called by the dialog. Without a seed a random one is used."""
        if self._builder is None:
            self._start_building(random_seed() if seed is None else seed, config)

    def random_map(self) -> None:
        """Dice button: a random map with the default settings, without questions."""
        self.generate_map(None, MapConfig())

    def reset_map(self) -> None:
        """Regenerate the data from the seed and settings. The artwork depends only on
        these two, so the cached images stay valid."""
        if self._builder is None and self.state:
            self.state.reset_world()
            self.camera.fit()
            self._show_message(f"Map reset to seed {self.state.world.seed}")

    # --- Fire simulation -------------------------------------------------------------
    @property
    def _fire_ready(self) -> bool:
        return self.state is not None and self._builder is None

    def toggle_simulation(self) -> None:
        if self._fire_ready:
            self.state.fire.toggle()

    def step_simulation(self) -> None:
        if not self._fire_ready:
            return
        fire = self.state.fire
        if fire.step_once():
            # A single tick also moves the flames and the smoke by the duration of one tick.
            self.renderer.effects.update(1 / fire.simulation.parameters.ticks_per_second, fire.simulation)
        else:
            self._show_message("Pause the simulation to advance single ticks")

    def reset_fire(self) -> None:
        """Only the fire starts again; map, camera and selection stay as they are."""
        if self._fire_ready:
            self.state.fire.reset()
            self._show_message("Fire reset")

    def _click_cell(self, cell: tuple[int, int] | None) -> None:
        """A click inspects the cell and, if it is unburned forest, sets it on fire."""
        self.state.select(cell)
        if cell and self.state.ignite(*cell):
            self._show_message(f"Fire started at {cell[0]}, {cell[1]}")

    def copy_seed(self) -> None:
        if self.state:
            copied = copy_to_clipboard(str(self.state.world.seed))
            self.interface.copied_time = 1.5 if copied else 0.0
            self._show_message("Seed copied to the clipboard" if copied else "The clipboard is not available")

    def toggle_grid(self) -> None:
        if self.state:
            self.state.show_grid = not self.state.show_grid

    def toggle_fullscreen(self) -> None:
        if not self.is_fullscreen:
            self.window_size = self.screen.get_size()
        self.is_fullscreen = not self.is_fullscreen
        self._open_window()
        self._cancel_drag()
        self._apply_size()

    def _show_message(self, text: str) -> None:
        self._message, self._message_time = text, MESSAGE_SECONDS

    # --- Building a map without freezing the window ---------------------------------
    def _start_building(self, seed: int, config: MapConfig) -> None:
        self._builder = self._build_map(seed, config)
        self.progress = (0.0, "Generating terrain")

    def _build_map(self, seed: int, config: MapConfig) -> Iterator[tuple[float, str]]:
        """The old map stays in use until the new one is complete."""
        try:
            world: WorldMap = generate_world(seed, config)
        except MapGenerationError as error:
            if self.state is None:  # there is no map to return to
                raise
            self.dialog.open(config, seed, str(error))
            return
        yield 0.02, "Painting trees and rocks"
        sprites = sprite_library(config.environment)
        renderer = WorldRenderer(world, sprites)
        yield from renderer.build()
        self.renderer = renderer
        self.interface.set_sprites(sprites)
        if self.state is None:
            self.state = AppState(world)
        else:
            self.state.set_world(world)
        self.camera.set_world_size(world.cols, world.rows)
        self._show_message(f"Map {seed} generated")

    @property
    def status(self) -> str:
        if self._builder is not None:
            return "Generating map"
        if self._dragging:
            return "Panning"
        if self._message_time > 0:
            return self._message
        return "Cell selected" if self.state.selected else "Ready"

    # --- Main loop --------------------------------------------------------------------
    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(config.TARGET_FPS) / 1000, 0.1)
                self.step(dt)
        finally:
            pygame.quit()

    def step(self, dt: float) -> None:
        self.handle_events()
        self.update(dt)
        self.render()
        pygame.display.flip()

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.get_surface()
                self._apply_size()
            elif event.type == pygame.WINDOWLEAVE:
                self.mouse = (-1, -1)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                self.toggle_fullscreen()
            elif self.dialog.is_open:  # the map and the panels receive nothing
                if event.type == pygame.MOUSEMOTION:
                    self.mouse = event.pos
                self.dialog.handle(event)
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event)
            else:
                if event.type == pygame.MOUSEMOTION:
                    self.mouse = event.pos
                if not self.interface.handle(event):
                    self._handle_map_mouse(event)

    def _handle_key(self, event: pygame.event.Event) -> None:
        if event.key == pygame.K_ESCAPE:
            if self.is_fullscreen:
                self.toggle_fullscreen()
            elif self.state:
                self.state.select(None)
        elif event.key == pygame.K_SPACE:
            self.toggle_simulation()
        elif event.key == pygame.K_n:
            self.step_simulation()
        elif event.key == pygame.K_m:
            self.open_map_dialog()
        elif event.key == pygame.K_d:
            self.random_map()
        elif event.key == pygame.K_r:
            self.reset_fire()
        elif event.key == pygame.K_g:
            self.toggle_grid()
        elif event.key == pygame.K_f:
            self.camera.fit()
        elif event.key == pygame.K_c:
            self.camera.reset()
        elif event.unicode == "+" or event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.camera.zoom_by(config.ZOOM_STEP)
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.camera.zoom_by(1 / config.ZOOM_STEP)

    def _handle_map_mouse(self, event: pygame.event.Event) -> None:
        if self.state is None:
            return
        viewport = self.interface.layout.viewport
        if event.type == pygame.MOUSEWHEEL and viewport.collidepoint(self.mouse):
            self.camera.zoom_by(config.ZOOM_STEP ** event.precise_y, self.mouse)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 2, 3) and viewport.collidepoint(event.pos):
            self._drag_start = event.pos
        elif event.type == pygame.MOUSEMOTION and self._drag_start:
            if not self._dragging:
                moved = pygame.Vector2(event.pos).distance_to(self._drag_start)
                if moved < DRAG_THRESHOLD:
                    return
                self._dragging = True
                _set_cursor(pygame.SYSTEM_CURSOR_SIZEALL)
                self.camera.pan(event.pos[0] - self._drag_start[0], event.pos[1] - self._drag_start[1])
            else:
                self.camera.pan(*event.rel)
        elif event.type == pygame.MOUSEBUTTONUP and self._drag_start:
            if not self._dragging and event.button == 1 and self._builder is None:
                self._click_cell(self.camera.screen_to_cell(*event.pos))
            self._cancel_drag()

    def _cancel_drag(self) -> None:
        if self._dragging:
            _set_cursor(pygame.SYSTEM_CURSOR_ARROW)
        self._drag_start = None
        self._dragging = False

    def update(self, dt: float) -> None:
        """Advance everything that changes over time. Never draws to the screen."""
        self.time += dt
        self.fps = self.clock.get_fps()
        self._message_time = max(0.0, self._message_time - dt)
        if self._builder is not None:
            self.progress = next(self._builder, None)
            if self.progress is None:
                self._builder = None
        if self._fire_ready and not self.dialog.is_open:  # the fire waits behind the dialog
            self._advance_fire(dt)
        keys = pygame.key.get_pressed()
        dx = keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]
        dy = keys[pygame.K_UP] - keys[pygame.K_DOWN]
        if (dx or dy) and not self.dialog.is_open:
            self.camera.pan(dx * config.KEY_PAN_SPEED * dt, dy * config.KEY_PAN_SPEED * dt)
        self.camera.update(dt)
        mouse = (-1, -1) if self.dialog.is_open else self.mouse  # no hover effects behind the dialog
        on_map = self.state and not self.interface.covers(mouse)
        self.hovered_cell = self.camera.screen_to_cell(*mouse) if on_map else None
        self.interface.update(dt, mouse)
        self.dialog.update(dt, self.mouse)

    def _advance_fire(self, dt: float) -> None:
        fire = self.state.fire
        was_running = not fire.paused
        fire.advance(dt)
        if was_running and fire.paused:
            self._show_message(f"The fire went out after {fire.simulation.tick} ticks")
        # The effects stand still while paused. Once the fire is out, the last smoke may drift away.
        moving = was_running or not fire.simulation.is_active
        self.renderer.effects.update(dt if moving else 0.0, fire.simulation)

    def render(self) -> None:
        if self.renderer:
            hovered = None if self._dragging or self._builder else self.hovered_cell
            self.renderer.draw(self.screen, self.camera, self.time, self.state.show_grid, hovered,
                               self.state.selected, self.state.fire.simulation, self.state.fire.paused)
        else:
            self.screen.fill(config.BACKGROUND)
        self.interface.draw(self.screen)
        self.dialog.draw(self.screen)


def _set_cursor(kind: int) -> None:
    try:
        pygame.mouse.set_cursor(kind)
    except pygame.error:
        pass  # some video drivers have no system cursors; this is only cosmetic
