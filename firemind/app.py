"""Application window and main loop.

Every frame has three separate steps:
    handle_events -> update(dt) -> render
`render` only reads data. The fire simulation runs inside `update` with its own
fixed time step, independent of the frame rate (see simulation/runner.py).
"""

import math
import os
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pygame

from firemind import config
from firemind.camera import Camera
from firemind.editor import HOUSE_TOOL, EditorTool, MapEditor, cells_between
from firemind.rendering.editor_art import draw_brush_outline, draw_planned_house, draw_protected, editor_art
from firemind.rendering.sprites import sprite_library
from firemind.rendering.world_renderer import WorldRenderer
from firemind.simulation.firebreaks import without_gaps
from firemind.simulation.runner import SimulationStatus
from firemind.simulation.weather import Weather, WindDirection
from firemind.state import AppState
from firemind.tools import INSPECT, TOOLS, MapTool
from firemind.ui.confirm_dialog import ConfirmDialog
from firemind.ui.dialog import Dialog
from firemind.ui.icons import icon
from firemind.ui.information_card import DEFAULT_WIND_SPEED
from firemind.ui.interface import Interface
from firemind.ui.map_dialog import MapDialog
from firemind.ui.results_dialog import ResultsDialog
from firemind.ui.scenario_dialogs import LoadDialog, SaveDialog
from firemind.utils.sdl import copy_to_clipboard, set_minimum_window_size
from firemind.world.generator import generate_world
from firemind.world.map_config import MAX_NAME_LENGTH, MapConfig, MapGenerationError, random_seed
from firemind.world.scenario import ScenarioError, differences, list_scenarios, load_scenario, save_scenario
from firemind.world.world_map import Cell, Content, WorldMap

DRAG_THRESHOLD = 5     # pixels the mouse must move before a click becomes a drag
EDITOR_OUTLINE = config.PRIMARY, 200  # colour and opacity of the cell outline in the editor
MESSAGE_SECONDS = 3.0  # how long a confirmation stays in the status bar
CURSORS = {"arrow": pygame.SYSTEM_CURSOR_ARROW, "crosshair": pygame.SYSTEM_CURSOR_CROSSHAIR,
           "invalid": pygame.SYSTEM_CURSOR_NO, "drag": pygame.SYSTEM_CURSOR_SIZEALL}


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
        self.editor: MapEditor | None = None       # exists only while the map is edited
        self.renderer: WorldRenderer | None = None
        self.camera = Camera(config.MAP_COLS, config.MAP_ROWS)
        self.interface = Interface(self, sprite_library(MapConfig().environment))
        self.dialog = MapDialog(self.ask_to_generate_map)
        self.confirm = ConfirmDialog()
        self.results = ResultsDialog(self.reset_fire, self.open_map_dialog)
        self.save_dialog = SaveDialog(self.save_scenario)
        self.load_dialog = LoadDialog(self.ask_to_load_scenario)
        self.scenario_folder = config.SCENARIO_FOLDER
        self._apply_size()

        self.clock = pygame.time.Clock()
        self.fps = 0.0
        self.time = 0.0
        self.running = True
        self.mouse = (-1, -1)
        self.hovered_cell: tuple[int, int] | None = None
        self.progress: tuple[float, str] | None = None
        self.building = "Generating map"  # what the progress card and the status bar say
        self._builder: Iterator[tuple[float, str]] | None = None
        self._message = ""
        self._message_time = 0.0
        self._drag_start: tuple[int, int] | None = None
        self._dragging = False
        self._brush: tuple[float, float] | None = None  # last position (in cells) of the current stroke of a brush or tool
        self._stroke_count = 0  # cells that the current stroke of a map tool has changed
        self.brush_cells: list[tuple[int, int]] = []    # cells below the mouse that the next click refers to
        self.cursor = "arrow"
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
        for dialog in (self.confirm, self.results, self.save_dialog, self.load_dialog):
            dialog.resize(*self.screen.get_size())
        self.camera.set_viewport(tuple(self.interface.layout.viewport))

    # --- Actions (used by buttons and keys) ---------------------------------------
    def open_map_dialog(self) -> None:
        """Open the settings, starting from those of the current map."""
        if self._fire_ready:
            self._cancel_drag()
            self.interface.release()
            self.dialog.open(self.state.world.config)

    def generate_map(self, seed: int | None, config: MapConfig) -> None:
        """Called by the dialog. Without a seed a random one is used."""
        if self._builder is None and self.editor is None:
            self.select_tool(INSPECT)  # at once, not only when the new map is ready
            self._start_building(random_seed() if seed is None else seed, config)

    def ask_to_generate_map(self, seed: int | None, config: MapConfig) -> None:
        self._ask_before_losing_changes("Generate a new map?", lambda: self.generate_map(seed, config))

    def ask_for_random_map(self) -> None:
        self._ask_before_losing_changes("Generate a new map?", self.random_map)

    def ask_to_reset_map(self) -> None:
        self._ask_before_losing_changes("Restore the generated map?", self.reset_map)

    def _ask_before_losing_changes(self, title: str, action: Callable[[], None]) -> None:
        """Carry out the action at once, or only after a question if there are changes that are not saved."""
        if not self._fire_ready:
            return
        if not self.state.unsaved:
            action()
            return
        self._cancel_drag()
        self.interface.release()
        self.confirm.open(title, "The map has changes that are not saved. They will be lost. "
                          "To keep them, cancel and save the scenario first (Ctrl+S).", "Discard", action)

    def random_map(self) -> None:
        """Dice button: a random map with the default settings, without questions."""
        self.generate_map(None, MapConfig())

    def reset_map(self) -> None:
        """Regenerate the data from the seed and settings. The artwork depends only on
        these two, so the cached images stay valid; only edited cells must be painted again."""
        if self._fire_ready and self.renderer.edited_cells:
            self._cancel_drag()
            self.select_tool(INSPECT)
            self.state.fire.reset()
            self._builder = self._restore_generated_map()
            self.building, self.progress = "Restoring map", (0.0, "Removing the edits")
        elif self._fire_ready:
            self.state.reset_world()
            self.camera.fit()
            self._show_message(f"Map reset to seed {self.state.world.seed}")

    # --- Scenarios ---------------------------------------------------------------------
    def open_save_dialog(self) -> None:
        if self._fire_ready:
            self._cancel_drag()
            self.interface.release()
            self.save_dialog.open(self.state.world.name[:MAX_NAME_LENGTH], self.scenario_folder)

    def save_scenario(self, path: Path, name: str) -> str | None:
        """Called by the dialog. Returns the problem if the file could not be written."""
        try:
            save_scenario(path, self.state.world, self.state.weather, name)
        except ScenarioError as error:
            return str(error)
        self.state.world = replace(self.state.world, name=name)
        self.state.unsaved = False
        self._show_message(f"Saved: {path.name}")
        return None

    def open_load_dialog(self) -> None:
        if self._fire_ready:
            self._cancel_drag()
            self.interface.release()
            self.load_dialog.open(list_scenarios(self.scenario_folder))

    def ask_to_load_scenario(self, path: Path) -> None:
        self._ask_before_losing_changes("Load another scenario?", lambda: self.load_scenario(path))

    def load_scenario(self, path: Path) -> None:
        if self._fire_ready:
            self.select_tool(INSPECT)
            self._builder = self._load_scenario(path)
            self.building, self.progress = "Loading scenario", (0.0, "Reading the file")

    # --- Weather --------------------------------------------------------------------------
    def set_weather(self, weather: Weather) -> None:
        if self._fire_ready:
            self.state.set_weather(weather)

    def change_wind(self, direction: WindDirection) -> None:
        """A direction needs some wind to be noticeable."""
        weather = self.state.weather
        speed = 0 if direction is WindDirection.CALM else weather.wind_speed or DEFAULT_WIND_SPEED
        self.set_weather(replace(weather, wind=direction, wind_speed=speed))

    # --- Fire simulation -------------------------------------------------------------
    @property
    def _fire_ready(self) -> bool:
        """The simulation can be used: there is a map and it is neither being built nor edited."""
        return self.state is not None and self._builder is None and self.editor is None

    def toggle_simulation(self) -> None:
        if self._fire_ready:
            self.state.fire.toggle()

    def step_simulation(self) -> None:
        if not self._fire_ready:
            return
        fire = self.state.fire
        was_active = fire.simulation.is_active
        if fire.step_once():
            # A single tick also moves the flames and the smoke by the duration of one tick.
            self.renderer.effects.update(1 / fire.simulation.parameters.ticks_per_second, fire.simulation)
            if was_active and not fire.simulation.is_active:
                self._show_results()
        else:
            self._show_message("Pause the simulation to advance single ticks")

    def reset_fire(self) -> None:
        """Only the fire starts again; map, camera and selection stay. The tool returns to Inspect."""
        if self._fire_ready:
            self.state.fire.reset()
            self.select_tool(INSPECT)
            self._show_message("Fire reset")

    def set_speed(self, speed: float) -> None:
        if self._fire_ready:
            self.state.fire.set_speed(speed)

    def _click_cell(self, cell: tuple[int, int] | None) -> None:
        """What happens is decided by the active tool. In the editor there are brush strokes instead."""
        message = self.state.tool.use(self.state, cell)
        if message:
            self._show_message(message)

    def _show_results(self) -> None:
        """The last flame has gone out."""
        self._show_message(f"The fire went out after {self.state.fire.simulation.tick} ticks")
        self._cancel_drag()
        self.interface.release()
        self.results.open(self.state.live, self.state.weather.summary)

    def select_tool(self, tool: MapTool) -> None:
        if self._fire_ready:
            self.state.tool = tool
            self._message_time = 0.0  # make room for the hint of the tool
            if not self._dragging:
                self._drag_start = None  # a click that began with the old tool must not use the new one

    # --- Map editor ----------------------------------------------------------------
    def edit_map(self) -> None:
        """Open the editor. A fire is never thrown away without asking."""
        if not self._fire_ready:
            return
        self._cancel_drag()
        self.interface.release()
        fire = self.state.fire
        if fire.status is SimulationStatus.READY and not fire.simulation.is_active:
            self._start_editing()
        else:
            self.confirm.open("Reset the fire to edit the map?",
                              "The map can only be edited before a fire. The current fire and all ignition points "
                              "will be removed; the map stays.", "Reset and Edit", self._reset_and_edit)

    def _reset_and_edit(self) -> None:
        self.state.fire.reset()
        self._start_editing()

    def _start_editing(self) -> None:
        self.select_tool(INSPECT)
        self.renderer.show_healthy_map()  # not a trace of an earlier fire
        self.editor = MapEditor(self.state.world)

    def select_editor_tool(self, tool: EditorTool) -> None:
        if self.editor:
            self.editor.tool = tool
            self._message_time = 0.0

    def apply_edits(self) -> None:
        """The draft becomes the map, with new statistics and an unburned simulation. Nothing is generated again."""
        if not self.editor:
            return
        self._end_stroke()
        count = self.editor.changed_count
        if self.editor.has_changes:
            self.renderer.keep_edits(self.editor.changes)
            self.state.set_world(self.editor.edited_map(), unsaved=True)
            self._leave_editor(f"Changes applied: {count} cell{'s' if count > 1 else ''}")
        else:
            self.renderer.cancel_edits({}, self.state.world.houses)  # everything that was painted has been painted back
            self._leave_editor("Editor closed, no changes to apply")

    def cancel_editing(self) -> None:
        """Forget the draft and show the map as it was."""
        if self.editor:
            self.renderer.cancel_edits({cell: self.editor.original_content(cell) for cell in self.editor.changes},
                                       self.editor.original.houses)
            self._leave_editor("Editing cancelled")

    def _begin_stroke(self, position: tuple[int, int]) -> None:
        self.mouse = position
        centre = self.camera.screen_to_cell(*position)
        if self.editor.tool is HOUSE_TOOL:
            if centre:
                start = perf_counter()
                changed, message = self.editor.click_house(centre)
                self._show_edits(changed)
                self._show_message(message)
                self._note_work_since(start)
            return
        cells = self._cells_at(position)
        problems = [self.editor.problem(cell) for cell in cells]
        if problems and all(problems):
            self._show_message(self.editor.problem(centre) if centre else problems[0])
        self.editor.begin_stroke()
        self._brush = self.camera.screen_to_world(*position)
        self._paint_to(position)

    def _end_stroke(self) -> None:
        """The mouse button was released: everything since it was pressed is one step for undo."""
        self._brush = None
        if self.editor:
            self.editor.end_stroke()

    def _begin_tool_stroke(self, position: tuple[int, int]) -> None:
        """A map tool that draws, for example firebreaks."""
        self.mouse, self._stroke_count = position, 0
        cell = self.camera.screen_to_cell(*position)
        problem = self.state.tool.problem(self.state, cell) if cell else None
        self._brush = self.camera.screen_to_world(*position)
        self._paint_to(position)
        if problem and not self._stroke_count:
            self._show_message(problem)

    def _draw_with_tool(self, centres: list[Cell]) -> None:
        tool, world = self.state.tool, self.state.world
        changed = tool.draw(self.state, [cell for cell in without_gaps(centres) if world.in_bounds(*cell)])
        if changed:
            self.renderer.change_cells(changed)
            self._stroke_count += len(changed)
            self._show_message(tool.summary(self._stroke_count))

    def _paint_to(self, position: tuple[int, int]) -> None:
        """Paint from the last position of the brush to this one, but only where the map is visible."""
        start, self._brush = self._brush, self.camera.screen_to_world(*position)
        ends = start, self._brush
        viewport = pygame.Rect(self.camera.viewport)
        on_screen = [self.camera.world_to_screen(*point) for point in ends]
        if not all(viewport.collidepoint(point) for point in on_screen):
            on_screen = viewport.clipline(*on_screen)  # the part of the line that is not covered by panels
            if not on_screen:
                return
            ends = [self.camera.screen_to_world(*point) for point in on_screen]
        start = perf_counter()
        if self.editor:
            cells = {cell for centre in cells_between(*ends) for cell in self.editor.cells_under_brush(*centre)}
            self._show_edits(self.editor.paint(sorted(cells)))
        else:
            self._draw_with_tool(cells_between(*ends))
        self._note_work_since(start)

    def _note_work_since(self, start: float) -> None:
        """If an edit has taken long, its picture is painted in the next frames. A preview shows it meanwhile."""
        self.renderer.note_work((perf_counter() - start) * 1000)

    def _show_edits(self, changed: dict[Cell, Content]) -> None:
        """Let the picture follow the draft."""
        for cell, (terrain, props) in changed.items():
            self.renderer.edit_cell(cell, terrain, props, is_original=cell not in self.editor.changes)
        self.renderer.edit_houses(self.editor.houses, self.editor.original.houses)

    def undo_edit(self) -> None:
        self._change_history("undo", "Undone")

    def redo_edit(self) -> None:
        self._change_history("redo", "Done again")

    def _change_history(self, name: str, message: str) -> None:
        if self.editor:
            self._end_stroke()
            start = perf_counter()
            possible = self.editor.can_undo if name == "undo" else self.editor.can_redo
            self._show_edits(getattr(self.editor, name)())
            self._show_message(message if possible else f"Nothing to {name}")
            self._note_work_since(start)

    def _cells_at(self, position: tuple[int, int]) -> list[tuple[int, int]]:
        """Cells below the brush. Its centre may also lie just outside the map, but not behind a panel."""
        if not self.editor or not pygame.Rect(self.camera.viewport).collidepoint(position):
            return []
        if self.editor.tool is HOUSE_TOOL:
            cell = self.camera.screen_to_cell(*position)
            house = cell and (self.editor.house_at(cell) or self.editor.planned_house(cell))
            return [part for part in house.cells() if self.editor.draft.in_bounds(*part)] if house else []
        x, y = self.camera.screen_to_world(*position)
        return self.editor.cells_under_brush(math.floor(x), math.floor(y))

    def set_brush_size(self, size: int) -> None:
        if self.editor:
            self.editor.brush_size = size

    def set_house_size(self, size: tuple[int, int]) -> None:
        if self.editor:
            self.editor.house_size = size

    def change_brush_size(self, step: int) -> None:
        if self.editor:
            self.editor.change_brush_size(step)

    def _leave_editor(self, message: str) -> None:
        self.editor = None
        self.interface.release()
        self._cancel_drag()
        self.select_tool(INSPECT)
        self._show_message(message)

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
        self.building, self.progress = "Generating map", (0.0, "Generating terrain")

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
        editor_art(config.environment)  # painted now, so that the editor opens without a delay
        self.renderer = renderer
        self.interface.set_sprites(sprites)
        if self.state is None:
            self.state = AppState(world)
        else:
            self.state.set_world(world)
        self.camera.set_world_size(world.cols, world.rows)
        self._show_message(f"Map {seed} generated")

    def _load_scenario(self, path: Path) -> Iterator[tuple[float, str]]:
        """Paint the generated map and then the saved differences. The old map stays in use until all is complete, also
        if the file turns out to be damaged."""
        try:
            scenario = load_scenario(path)
        except ScenarioError as error:
            self._show_message(f"Not loaded: {error}")
            return
        world, generated = scenario.world, scenario.generated
        yield 0.02, "Painting trees and rocks"
        sprites = sprite_library(world.config.environment)
        renderer = WorldRenderer(generated, sprites)
        for progress, label in renderer.build():
            yield 0.7 * progress, label
        for progress in renderer.replace_contents(differences(world, generated), world.houses):
            yield 0.7 + 0.3 * progress, "Adding the saved changes"
        editor_art(world.config.environment)
        self.renderer = renderer
        self.interface.set_sprites(sprites)
        self.state.weather = scenario.weather
        self.state.set_world(world)
        self.camera.set_world_size(world.cols, world.rows)
        self._show_message(f"Loaded: {world.name}")

    def _restore_generated_map(self) -> Iterator[tuple[float, str]]:
        """Reset after an edit: the generated data, and the picture of the edited cells in small steps."""
        world = generate_world(self.state.world.seed, self.state.world.config)
        for progress in self.renderer.restore_generated_map(world):
            yield progress, "Removing the edits"
        self.state.set_world(world)
        self.camera.fit()
        self._show_message(f"Map reset to seed {world.seed}")

    @property
    def status(self) -> str:
        if self._builder is not None:
            return self.building
        if self._dragging:
            return "Panning"
        if self._message_time > 0:
            return self._message
        if self.editor:
            return f"Editor Mode: {self.editor.tool.label}"
        return self.state.tool.hint or ("Cell selected" if self.state.selected else "Ready")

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

    @property
    def _modal(self) -> MapDialog | Dialog | None:
        """The open dialog. It receives all input; the map and the panels receive nothing."""
        return next((dialog for dialog in self._dialogs if dialog.is_open), None)

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._quit()
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.get_surface()
                self._apply_size()
            elif event.type == pygame.WINDOWLEAVE:
                self.mouse = (-1, -1)
            elif event.type == pygame.WINDOWFOCUSLOST:
                self._end_stroke()  # the release of the button would not be noticed
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_F11:
                self.toggle_fullscreen()
            elif self._modal:
                if event.type == pygame.MOUSEMOTION:
                    self.mouse = event.pos
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self.select_tool(INSPECT)
                self._modal.handle(event)
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event)
            else:
                if event.type == pygame.MOUSEMOTION:
                    self.mouse = event.pos
                if not self.interface.handle(event):
                    self._handle_map_mouse(event)

    @property
    def _dialogs(self) -> tuple:
        return self.dialog, self.confirm, self.results, self.save_dialog, self.load_dialog

    def _quit(self) -> None:
        """Closing the window asks once if work would be lost; closing it again always works."""
        unsaved = self.state is not None and (self.state.unsaved or (self.editor is not None and self.editor.has_changes))
        if not unsaved or self.confirm.is_open:
            self.running = False
            return
        for dialog in self._dialogs:
            if dialog.is_open:
                dialog.close()
        self._end_stroke()
        self._cancel_drag()
        self.interface.release()
        self.confirm.open("Quit without saving?", "The map has changes that are not saved. They will be lost.", "Quit",
                          self._stop)

    def _stop(self) -> None:
        self.running = False

    def _handle_control_key(self, key: int) -> None:
        actions = {pygame.K_z: self.undo_edit, pygame.K_y: self.redo_edit, pygame.K_s: self.open_save_dialog,
                   pygame.K_o: self.open_load_dialog}
        if key in actions:
            actions[key]()

    def _handle_key(self, event: pygame.event.Event) -> None:
        # Alt Gr is reported as Ctrl + Alt; some keyboards need it to type [ and ].
        if event.mod & pygame.KMOD_CTRL and not event.mod & pygame.KMOD_ALT:
            self._handle_control_key(event.key)
        elif event.key == pygame.K_ESCAPE:
            self._escape()
        elif event.key == pygame.K_SPACE:
            self.toggle_simulation()
        elif event.key == pygame.K_n:
            self.step_simulation()
        elif event.key == pygame.K_m:
            self.open_map_dialog()
        elif event.key == pygame.K_e:
            self.edit_map()
        elif event.key == pygame.K_d:
            self.ask_for_random_map()
        elif event.key == pygame.K_r:
            self.reset_fire()
        elif event.key == pygame.K_g:
            self.toggle_grid()
        elif event.key == pygame.K_HOME:
            self.camera.fit()
        elif event.key == pygame.K_c:
            self.camera.reset()
        elif event.unicode == "+" or event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.camera.zoom_by(config.ZOOM_STEP)
        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.camera.zoom_by(1 / config.ZOOM_STEP)
        elif event.unicode == "[" or event.key == pygame.K_LEFTBRACKET:  # on some keyboards typed with Alt Gr
            self.change_brush_size(-1)
        elif event.unicode == "]" or event.key == pygame.K_RIGHTBRACKET:
            self.change_brush_size(1)
        else:
            for tool in TOOLS:
                if event.key == ord(tool.shortcut.lower()):  # key codes of letters are their characters
                    self.select_tool(tool)

    def _escape(self) -> None:
        """Leave the editor, or go back to Inspect without a selection. If there is nothing to undo,
        leave fullscreen."""
        if self.editor:
            self.cancel_editing()
        elif self._fire_ready and (self.state.tool is not INSPECT or self.state.selected):
            self.select_tool(INSPECT)
            self.state.select(None)
        elif self.is_fullscreen:
            self.toggle_fullscreen()

    def _handle_map_mouse(self, event: pygame.event.Event) -> None:
        if self.state is None:
            return
        viewport = self.interface.layout.viewport
        if event.type == pygame.MOUSEWHEEL and viewport.collidepoint(self.mouse):
            self.camera.zoom_by(config.ZOOM_STEP ** event.precise_y, self.mouse)
        elif (self.editor or (self._fire_ready and self.state.tool.draws)) and self._handle_brush(event):
            pass
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 2, 3) and viewport.collidepoint(event.pos):
            self._drag_start = event.pos
        elif event.type == pygame.MOUSEMOTION and self._drag_start:
            if not self._dragging:
                moved = pygame.Vector2(event.pos).distance_to(self._drag_start)
                if moved < DRAG_THRESHOLD:
                    return
                self._dragging = True
                self.camera.pan(event.pos[0] - self._drag_start[0], event.pos[1] - self._drag_start[1])
            else:
                self.camera.pan(*event.rel)
        elif event.type == pygame.MOUSEBUTTONUP and self._drag_start:
            if not self._dragging and event.button == 1 and self._builder is None:
                self._click_cell(self.camera.screen_to_cell(*event.pos))
            self._cancel_drag()

    def _handle_brush(self, event: pygame.event.Event) -> bool:
        """In the editor and with a drawing tool the left button paints; the other buttons still move the map.
        Returns True if the event belongs to the brush."""
        if event.type == pygame.MOUSEMOTION and self._brush:
            if event.buttons[0]:
                self._paint_to(event.pos)
            else:
                self._end_stroke()  # released outside the window
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and self._brush:
            return True  # one thing at a time
        if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) and event.button == 1:
            if event.type == pygame.MOUSEBUTTONUP:
                self._end_stroke()
            elif not self._drag_start and self.interface.layout.viewport.collidepoint(event.pos):
                self._begin_stroke(event.pos) if self.editor else self._begin_tool_stroke(event.pos)
            return True
        return False

    def _cancel_drag(self) -> None:
        """Stop moving the map or painting."""
        self._end_stroke()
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
        blocked = self._modal is not None  # the fire waits behind a dialog
        if self.state and self._builder is None and (not blocked or self.results.is_open):  # the last smoke drifts away
            self._advance_fire(dt)
        keys = pygame.key.get_pressed()
        dx = keys[pygame.K_LEFT] - keys[pygame.K_RIGHT]
        dy = keys[pygame.K_UP] - keys[pygame.K_DOWN]
        if (dx or dy) and not blocked:
            self.camera.pan(dx * config.KEY_PAN_SPEED * dt, dy * config.KEY_PAN_SPEED * dt)
        self.camera.update(dt)
        if self._brush and self.mouse != (-1, -1):
            self._paint_to(self.mouse)  # the map may have moved below the resting mouse
        mouse = (-1, -1) if blocked else self.mouse  # no hover effects behind the dialog
        self.hovered_cell = self.camera.screen_to_cell(*mouse) if self.state else None
        self.brush_cells = self._cells_at(mouse)
        self._update_cursor()
        self.interface.update(dt, mouse)
        self.dialog.update(dt, self.mouse)
        for dialog in self._dialogs[1:]:
            dialog.update(dt, self.mouse)

    def _update_cursor(self) -> None:
        """The mouse pointer shows what a click would do. Outside the map it is the normal arrow."""
        cursor = "arrow"
        if self._dragging:
            cursor = "drag"
        elif self.editor and self.brush_cells:
            cursor = "invalid" if self._protected_cells() == self.brush_cells else "crosshair"
        elif self.hovered_cell and self._fire_ready:
            tool = self.state.tool
            cursor = "invalid" if tool.problem(self.state, self.hovered_cell) else tool.cursor
        if cursor != self.cursor:
            self.cursor = cursor
            _set_cursor(CURSORS[cursor])

    def _advance_fire(self, dt: float) -> None:
        fire = self.state.fire
        was_running = not fire.paused
        fire.advance(dt)
        if was_running and fire.paused:
            self._show_results()
        # The effects stand still while paused. Once the fire is out, the last smoke may drift away.
        moving = was_running or not fire.simulation.is_active
        self.renderer.effects.update(dt if moving else 0.0, fire.simulation)

    def render(self) -> None:
        if self.editor:
            self._render_editor_map()
        elif self.renderer:
            state, tool = self.state, self.state.tool
            hovered, selected = None if self._dragging or self._builder else self.hovered_cell, state.selected
            if hovered and tool.problem(state, hovered):
                hovered = None  # no outline where the tool cannot be used
            elif hovered == selected and tool is not INSPECT:
                selected = None  # the outline of the tool is more important than that of the selection
            self.renderer.draw(self.screen, self.camera, self.time, state.show_grid, hovered, selected,
                               state.fire.simulation, state.fire.paused, tool.outline)
            waiting = {cell: state.world.terrain_at(*cell) for cell in self.renderer.pending_cells()}
            if waiting:  # firebreaks that are painted during the next frames
                editor_art(state.world.config.environment).draw_preview(self.screen, self.camera, waiting)
        else:
            self.screen.fill(config.BACKGROUND)
        self.interface.draw(self.screen)
        self.dialog.draw(self.screen)
        for dialog in self._dialogs[1:]:
            dialog.draw(self.screen)

    def _protected_cells(self) -> list[Cell]:
        """Cells below the mouse where a click would do nothing because of the rules."""
        editor = self.editor
        if editor.tool is not HOUSE_TOOL:
            return [cell for cell in self.brush_cells if editor.problem(cell)]
        cell = self.camera.screen_to_cell(*self.mouse)
        if cell is None or editor.house_at(cell) or not editor.house_problem(editor.planned_house(cell)):
            return []
        return self.brush_cells

    def _render_editor_map(self) -> None:
        """The map with all edits, and what a click would do to each cell below the brush:
        new terrain is translucent, protected cells are red, all others stay as they are."""
        state, editor, art = self.state, self.editor, editor_art(self.state.world.config.environment)
        cells = [] if self._dragging else self.brush_cells
        protected = self._protected_cells() if cells else []
        single = cells[0] if len(cells) == 1 and not protected else None
        self.renderer.draw(self.screen, self.camera, self.time, state.show_grid, single, None,
                           state.fire.simulation, state.fire.paused, EDITOR_OUTLINE)
        # A quick stroke with a large brush is painted during the next frames; until then its preview remains.
        previews = {cell: editor.draft.terrain_at(*cell) for cell in self.renderer.pending_cells()}
        art.draw_preview(self.screen, self.camera, previews | (editor.plan(cells) if cells else {}))
        cell = self.camera.screen_to_cell(*self.mouse) if cells and editor.tool is HOUSE_TOOL else None
        removes = cell is not None and editor.house_at(cell) is not None
        if cell and not removes and not protected:
            draw_planned_house(self.screen, self.camera, editor.planned_house(cell))
        draw_protected(self.screen, self.camera, protected)
        if cells and not single:
            draw_brush_outline(self.screen, self.camera, cells, removes)


def _set_cursor(kind: int) -> None:
    try:
        pygame.mouse.set_cursor(kind)
    except pygame.error:
        pass  # some video drivers have no system cursors; this is only cosmetic
