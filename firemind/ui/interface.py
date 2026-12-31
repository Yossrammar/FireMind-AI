"""The complete interface around the map: bars, panels, tooltips and progress card."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from firemind.config import (APP_NAME, BACKGROUND, BORDER, FIRE, FIRE_COLORS, MUTED, PANEL, PRIMARY, SECONDARY,
                             SIMULATION_SPEEDS, TEXT, WARNING, ZOOM_STEP)
from firemind.rendering.sprites import SpriteLibrary
from firemind.simulation.damage import HouseStatus
from firemind.simulation.fire_state import FireState
from firemind.simulation.runner import SimulationStatus
from firemind.tools import TOOLS, MapTool
from firemind.ui.editor_panel import EditorPanel
from firemind.ui.icons import icon
from firemind.ui.information_card import InformationCard, draw_weather_badge
from firemind.ui.layout import SIMULATION_HEIGHTS, compute_layout
from firemind.ui.theme import draw_box, draw_paragraph, draw_text, font
from firemind.ui.widgets import Button, Segmented, Slider, Switch, ToolButton
from firemind.utils.drawing import blank, lerp_color
from firemind.world.terrain import TERRAIN_INFO, VEGETATION, Terrain

if TYPE_CHECKING:
    from firemind.app import App

GAP = 10       # space between cards
PAD = 14       # space inside cards
TOOLTIP_DELAY = 0.45

LEGEND = (Terrain.DENSE_FOREST, Terrain.SPARSE_FOREST, Terrain.BUSH, Terrain.GRASS, Terrain.WATER,
          Terrain.ROCK, Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING, Terrain.FIREBREAK)
LEGEND_ROWS = 20, 27  # height of a row: the legend uses the available space between these limits
SHORTCUTS = (("Drag", "Pan, or arrow keys"), ("Wheel", "Zoom at cursor"), ("Esc", "Inspect, deselect"))
EDITOR_SHORTCUTS = (("Left", "Hold to paint"), ("Right", "Drag to pan"), ("Ctrl+Z", "Undo"), ("Ctrl+Y", "Redo"),
                    ("[  ]", "Brush size"), ("Wheel", "Zoom at cursor"), ("Esc", "Cancel editing"))  # a small window shows the first
TOOL_COLUMNS = 2
MOUSE_EVENTS = pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.MOUSEWHEEL
EDITOR_BADGE_WIDTH = 118

# States counted in the simulation bar: label, colour of the dot, width of the column.
FIRE_COUNTS = ((FireState.IGNITING, FIRE_COLORS["hot"], 92), (FireState.BURNING, FIRE, 96),
               (FireState.SMOLDERING, FIRE_COLORS["ember"], 118), (FireState.BURNED, MUTED, 96))
FIRE_HINT = "F: ignite tool   ·   Space: play / pause   ·   N: one tick   ·   R: reset fire"
EDITOR_HINT = "The simulation is available again after editing"
FIRE_COUNTS_WIDTH = 484  # all counts including the houses
STATUS_COLORS = {SimulationStatus.READY: MUTED, SimulationStatus.RUNNING: PRIMARY,
                 SimulationStatus.PAUSED: WARNING, SimulationStatus.EXTINGUISHED: TEXT}


class Interface:
    def __init__(self, app: App, sprites: SpriteLibrary):
        self.app = app
        camera = app.camera
        self.new_map = Button("new_map", app.open_map_dialog, "New Map", "Configure and generate a map  (M)",
                              primary=True)
        self.save = Button("save", app.open_save_dialog, tooltip="Save the scenario  (Ctrl+S)")
        self.load = Button("load", app.open_load_dialog, tooltip="Load a scenario  (Ctrl+O)")
        self.edit_map = Button("pencil", app.edit_map, "Edit Map", "Open the map editor  (E)")
        self.random_map = Button("dice", app.ask_for_random_map, tooltip="Instant random map with default settings  (D)")
        self.reset = Button("reset", app.ask_to_reset_map, "Reset", "Restore the generated map, camera and fire")
        self.fullscreen = Button("fullscreen", app.toggle_fullscreen, tooltip="Toggle fullscreen  (F11)")
        self.zoom_out = Button("minus", lambda: camera.zoom_by(1 / ZOOM_STEP), tooltip="Zoom out  (-)")
        self.zoom_in = Button("plus", lambda: camera.zoom_by(ZOOM_STEP), tooltip="Zoom in  (+)")
        self.zoom = Slider(lambda: camera.zoom_fraction, camera.set_zoom_fraction)
        self.fit = Button("fit", camera.fit, "Fit map", "Show the whole map  (Home)")
        self.reset_camera = Button("target", camera.reset, "Reset camera", "Centre the map at 100% zoom  (C)")
        self.grid = Switch("grid", "Show grid", lambda: app.state is not None and app.state.show_grid, app.toggle_grid,
                           "Outline the logical cells  (G)")
        self.play = Button("play", app.toggle_simulation, primary=True)
        self.step = Button("step", app.step_simulation)
        self.reset_fire = Button("reset_fire", app.reset_fire, tooltip="Reset the fire, keep the map  (R)")
        self.speed = Segmented([(speed, f"{speed:g}×") for speed in SIMULATION_SPEEDS],
                               lambda: app.state.fire.speed if app.state else 1, app.set_speed)
        self.simulation_widgets = [self.play, self.step, self.reset_fire, self.speed]
        self.tools = [self._tool_button(tool) for tool in TOOLS]
        self.copy_seed = Button("copy", app.copy_seed, tooltip="Copy seed")
        self.copied_time = 0.0  # seconds during which the copy button shows its confirmation
        self.information = InformationCard(app)
        self._fixed_widgets = [self.save, self.load, self.edit_map, self.new_map, self.random_map, self.reset, self.fullscreen, self.zoom_out, self.zoom_in, self.zoom,
                        self.fit, self.reset_camera, self.grid, self.copy_seed, *self.simulation_widgets, *self.tools]
        self.editor_panel = EditorPanel(app)
        self.set_sprites(sprites)
        self._thumbnail = None
        self._thumbnail_key = None
        self._hover_time = 0.0
        self._hover_widget = None

    def _tool_button(self, tool: MapTool) -> ToolButton:
        app = self.app
        return ToolButton(tool.icon, lambda: app.select_tool(tool), tool.label, f"{tool.tooltip}  ({tool.shortcut})",
                          lambda: app.editor is None and tool is (app.state.tool if app.state else TOOLS[0]))

    def set_sprites(self, sprites: SpriteLibrary) -> None:
        """Paint the legend in the colours of the current environment."""
        self.swatches = {terrain: _legend_swatch(terrain, sprites) for terrain in LEGEND}

    # --- Layout -----------------------------------------------------------------
    def resize(self, width: int, height: int) -> None:
        self.layout = area = compute_layout(width, height)
        self.window = pygame.Rect(0, 0, width, height)
        self.information.preset.is_open = False
        middle = area.top.centery - 17
        self.fullscreen.rect = pygame.Rect(area.top.right - 12 - 36, middle, 36, 34)
        self.reset.rect = pygame.Rect(self.fullscreen.rect.left - 8 - 92, middle, 92, 34)
        self.random_map.rect = pygame.Rect(self.reset.rect.left - 8 - 36, middle, 36, 34)
        self.new_map.rect = pygame.Rect(self.random_map.rect.left - 6 - 116, middle, 116, 34)
        self.edit_map.rect = pygame.Rect(self.new_map.rect.left - 8 - 112, middle, 112, 34)
        self.load.rect = pygame.Rect(self.edit_map.rect.left - 8 - 36, middle, 36, 34)
        self.save.rect = pygame.Rect(self.load.rect.left - 6 - 36, middle, 36, 34)

        # Left panel: the cards are stacked; the shortcut card appears only if there is room for all.
        x, inner = area.left.left + GAP, area.left.width - 2 * GAP
        self.controls_card = pygame.Rect(x, area.left.top + GAP, inner, 198)
        left, width = x + PAD, inner - 2 * PAD
        y = self.controls_card.top + 38
        self.zoom_out.rect = pygame.Rect(left, y, 30, 30)
        self.zoom_in.rect = pygame.Rect(left + width - 30, y, 30, 30)
        self.zoom.rect = pygame.Rect(left + 34, y, width - 68, 30)
        self.fit.rect = pygame.Rect(left, y + 40, width, 32)
        self.reset_camera.rect = pygame.Rect(left, y + 78, width, 32)
        self.grid.rect = pygame.Rect(left, y + 120, width, 28)
        lines = -(-len(self.tools) // TOOL_COLUMNS)
        tools_height = 46 + 40 * lines
        room = area.left.bottom - self.controls_card.bottom - tools_height - 3 * GAP - 44
        self.legend_row = min(max(room // len(LEGEND), LEGEND_ROWS[0]), LEGEND_ROWS[1])
        self.legend_card = pygame.Rect(x, self.controls_card.bottom + GAP, inner, 44 + self.legend_row * len(LEGEND))
        self.shortcut_card = pygame.Rect(x, self.legend_card.bottom + GAP, inner, 44 + 24 * len(SHORTCUTS))
        self.tools_card = pygame.Rect(x, self.shortcut_card.bottom + GAP, inner, tools_height)
        self.show_shortcuts = self.tools_card.bottom + GAP <= area.left.bottom
        if not self.show_shortcuts:
            self.tools_card.top = self.shortcut_card.top
        column = (width + 8) // TOOL_COLUMNS
        for i, button in enumerate(self.tools):
            button.rect = pygame.Rect(left + column * (i % TOOL_COLUMNS), self.tools_card.top + 38 + 40 * (i // TOOL_COLUMNS),
                                      column - 8, 34)

        # While editing there are no map tools; their place shows the shortcuts of the editor.
        self.editor_shortcut_card = self.shortcut_card.union(self.tools_card) if self.show_shortcuts else self.tools_card.copy()

        x, inner = area.right.left + GAP, area.right.width - 2 * GAP
        self.cell_card = pygame.Rect(x, area.right.top + GAP, inner, 214)
        height = min(max(area.right.bottom - self.cell_card.bottom - 86 - 3 * GAP, 272), 320)
        self.stats_card = pygame.Rect(x, self.cell_card.bottom + GAP, inner, height)
        self.information.resize(self.stats_card)
        self.seed_card = pygame.Rect(x, self.stats_card.bottom + GAP, inner, 86)
        self.copy_seed.rect = pygame.Rect(self.seed_card.right - PAD - 28, self.seed_card.bottom - 34, 28, 26)
        self.editor_panel.resize(area.right)

        # Simulation bar: buttons, speed, status and tick, then the fire statistics. In a narrow
        # window the statistics get a row of their own.
        bar, one_row = area.simulation, area.simulation.height == SIMULATION_HEIGHTS[0]
        x, y = bar.left + 12, bar.top + 7
        for button, width, gap in ((self.play, 44, 6), (self.step, 36, 6), (self.reset_fire, 36, 14)):
            button.rect = pygame.Rect(x, y, width, 34)
            x += width + gap
        self.speed.rect = pygame.Rect(x, y, 44 * len(SIMULATION_SPEEDS), 34)
        self.status_position = (self.speed.rect.right + 16, y + 17)
        self.counts_position = ((bar.right - 12 - FIRE_COUNTS_WIDTH, y + 17) if one_row else (bar.left + 14, bar.bottom - 18))

    # --- Input ------------------------------------------------------------------
    def handle(self, event: pygame.event.Event) -> bool:
        if self.information.preset.is_open and event.type in MOUSE_EVENTS:  # the list lies on top of everything else
            self.information.preset.handle_list(event, self.window)
            return True
        return any(widget.handle(event) for widget in self.active_widgets)

    @property
    def widgets(self) -> list:
        """Everything that is visible while the map is not edited."""
        return self._fixed_widgets + self.information.widgets

    @property
    def active_widgets(self) -> list:
        """The editor replaces the widgets of the right sidebar and the map tools."""
        if self.app.editor is None:
            return self.widgets
        return [widget for widget in self._fixed_widgets if widget is not self.copy_seed and widget not in self.tools
                ] + self.editor_panel.widgets

    def release(self) -> None:
        """Forget pressed widgets, for example when a dialog takes over the mouse."""
        self.information.preset.is_open = False
        for widget in self.widgets + self.editor_panel.widgets:
            widget.pressed = False

    def update(self, dt: float, mouse) -> None:
        ready = self.app.progress is None and self.app.editor is None
        self.new_map.enabled = self.random_map.enabled = self.reset.enabled = ready
        self.edit_map.enabled = self.save.enabled = self.load.enabled = ready and self.app.state is not None
        self.information.update()
        self.editor_panel.update()
        self.fullscreen.icon_name = "windowed" if self.app.is_fullscreen else "fullscreen"
        self.copied_time = max(0.0, self.copied_time - dt)
        self.copy_seed.enabled = self.app.state is not None
        self.copy_seed.icon_name = "check" if self.copied_time else "copy"
        self.copy_seed.tooltip = "Copied" if self.copied_time else "Copy seed"
        self._update_simulation_bar(ready=self.app.state is not None and ready)
        for button in self.tools:
            button.enabled = self.app.state is not None and ready
        for widget in self.information.weather_widgets:
            widget.enabled = ready
        if self.information.preset.is_open:
            mouse = (-1, -1)  # no hover effects below the open list
        hovered = None
        for widget in self.active_widgets:
            widget.update(dt, mouse)
            if widget.tooltip and widget.rect.collidepoint(mouse):
                hovered = widget
        self._hover_time = self._hover_time + dt if hovered is self._hover_widget else 0.0
        self._hover_widget = hovered

    def _update_simulation_bar(self, ready: bool) -> None:
        """Buttons follow the simulation, so it does not matter whether a key or a click changed it."""
        for widget in self.simulation_widgets:
            widget.enabled = ready
        if not ready:
            return
        runner = self.app.state.fire
        self.play.icon_name = "play" if runner.paused else "pause"
        self.play.tooltip = ("Pause" if not runner.paused else "Start" if runner.simulation.tick == 0 else "Resume") + "  (Space)"
        self.step.enabled = runner.paused
        self.step.tooltip = "Advance one tick  (N)" if runner.paused else "Single steps are available while paused  (N)"
        self.reset_fire.enabled = runner.simulation.tick > 0 or runner.simulation.is_active
        speed = self.speed.hovered_value or runner.speed
        self.speed.tooltip = f"Simulation speed {speed:g}×: {speed * runner.simulation.parameters.ticks_per_second:g} ticks per second"

    # --- Drawing ------------------------------------------------------------------
    def draw(self, screen: pygame.Surface) -> None:
        area = self.layout
        for panel in (area.left, area.right, area.top, area.status, area.simulation):
            screen.fill(SECONDARY, panel)
        for start, end in ((area.top.bottomleft, area.top.bottomright), (area.status.topleft, area.status.topright),
                           (area.simulation.topleft, area.simulation.topright)):
            pygame.draw.line(screen, BORDER, start, end)
        pygame.draw.line(screen, BORDER, (area.left.right - 1, area.left.top), (area.left.right - 1, area.left.bottom))
        pygame.draw.line(screen, BORDER, area.right.topleft, area.right.bottomleft)

        self._draw_top_bar(screen)
        self._draw_controls(screen)
        self._draw_legend(screen)
        if self.app.editor:
            self._draw_shortcuts(screen, self.editor_shortcut_card, EDITOR_SHORTCUTS)
            self.editor_panel.draw(screen)
            pygame.draw.rect(screen, PRIMARY, area.viewport, 2)
        else:
            if self.show_shortcuts:
                self._draw_shortcuts(screen, self.shortcut_card, SHORTCUTS)
            self._draw_card(screen, self.tools_card, "Map tools")
        if self.app.state and not self.app.editor:
            draw_weather_badge(screen, area.viewport, self.app.state.weather)
            self._draw_cell_information(screen)
            self.information.draw(screen)
            self._draw_scenario(screen)
        if self.app.state:
            self._draw_simulation_bar(screen)
        self._draw_status_bar(screen)
        for widget in self.active_widgets:
            if widget is not self.copy_seed or self.app.state:
                widget.draw(screen)
        if self.app.progress is not None:
            self._draw_progress(screen, *self.app.progress)
        if self.information.preset.is_open:
            self.information.preset.draw_list(screen, self.window)
        self._draw_tooltip(screen)

    @staticmethod
    def _draw_card(screen: pygame.Surface, rect: pygame.Rect, title: str) -> None:
        draw_box(screen, rect, PANEL, 10, BORDER)
        draw_text(screen, title, (rect.left + PAD, rect.top + 20), 13, TEXT, "semibold")

    @staticmethod
    def _draw_row(screen: pygame.Surface, rect: pygame.Rect, y: float, label: str, value: str) -> None:
        width = draw_text(screen, value, (rect.right - PAD, y), 14, TEXT, "semibold", "midright").width
        draw_text(screen, label, (rect.left + PAD, y), 13, MUTED, max_width=rect.width - 2 * PAD - width - 8)

    def _draw_top_bar(self, screen: pygame.Surface) -> None:
        bar = self.layout.top
        screen.blit(icon("logo", 34), (bar.left + 14, bar.centery - 18))
        name = draw_text(screen, "FireMind", (bar.left + 57, bar.centery - 1), 21, TEXT, "bold")
        draw_text(screen, "AI", (name.right + 6, bar.centery - 1), 21, FIRE, "bold")
        if self.app.state:
            view = self.layout.viewport
            draw_text(screen, "Scenario", (view.left + PAD, bar.centery - 11), 13, MUTED)
            room = self.save.rect.left - view.left - 2 * PAD - (EDITOR_BADGE_WIDTH + 16 if self.app.editor else 0)
            name = draw_text(screen, self.app.state.world.name, (view.left + PAD, bar.centery + 7), 17, TEXT, "semibold",
                             max_width=room)
            if self.app.editor:
                badge = pygame.Rect(max(name.right, view.left + PAD + 52) + 16, bar.centery - 13, EDITOR_BADGE_WIDTH, 26)
                draw_box(screen, badge, lerp_color(SECONDARY, PRIMARY, 0.24), 7, PRIMARY)
                screen.blit(icon("pencil", 14, PRIMARY), (badge.left + 10, badge.centery - 7))
                draw_text(screen, "Editor Mode", (badge.left + 31, badge.centery - 1), 13, TEXT, "semibold")

    def _draw_controls(self, screen: pygame.Surface) -> None:
        card = self.controls_card
        self._draw_card(screen, card, "Map controls")
        draw_text(screen, f"{self.app.camera.zoom_percent:.0f}%", (card.right - PAD, card.top + 20), 13, PRIMARY,
                  "semibold", "midright")

    def _draw_legend(self, screen: pygame.Surface) -> None:
        card = self.legend_card
        self._draw_card(screen, card, "Terrain legend")
        selected = None
        if self.app.state and self.app.state.selected and not self.app.editor:
            selected = self.app.state.world.terrain_at(*self.app.state.selected)
        for i, terrain in enumerate(LEGEND):
            y = card.top + 35 + self.legend_row // 2 + self.legend_row * i
            picture, height = self.swatches[terrain], self.legend_row - 4
            if height < picture.get_height():
                picture = pygame.transform.smoothscale(picture, (picture.get_width(), height))
            screen.blit(picture, picture.get_rect(midleft=(card.left + PAD, y)))
            color = PRIMARY if terrain == selected else TEXT
            draw_text(screen, TERRAIN_INFO[terrain].label, (card.left + PAD + 44, y - 1), 14, color)

    def _draw_shortcuts(self, screen: pygame.Surface, card: pygame.Rect, shortcuts: tuple) -> None:
        self._draw_card(screen, card, "Navigation")
        for i, (key, action) in enumerate(shortcuts[:(card.height - 40) // 24]):
            y = card.top + 47 + 24 * i
            draw_text(screen, key, (card.left + PAD, y), 13, TEXT, "semibold")
            draw_text(screen, action, (card.left + PAD + 62, y), 13, MUTED, max_width=card.width - 2 * PAD - 62)

    def _draw_cell_information(self, screen: pygame.Surface) -> None:
        card, state = self.cell_card, self.app.state
        self._draw_card(screen, card, "Selected cell")
        if state.selected is None:
            picture = icon("cursor", 30, lerp_color(PANEL, MUTED, 0.7))
            screen.blit(picture, picture.get_rect(center=(card.centerx, card.centery - 14)))
            draw_text(screen, "Click the map to inspect a cell", (card.centerx, card.centery + 24), 13, MUTED,
                      anchor="center", max_width=card.width - 2 * PAD)
            return
        col, row = state.selected
        terrain = state.world.terrain_at(col, row)
        info = TERRAIN_INFO[terrain]
        size = 66
        renderer = self.app.renderer
        key = state.selected, id(renderer), renderer.landscape.revision_at(col, row)  # the fire may change the picture
        if self._thumbnail_key != key:
            self._thumbnail_key = key
            self._thumbnail = self.app.renderer.thumbnail(state.selected, size)
        frame = pygame.Rect(card.left + PAD, card.top + 40, size, size)
        screen.blit(self._thumbnail, frame)
        pygame.draw.rect(screen, BORDER, frame.inflate(2, 2), 1, border_radius=3)
        text_left = frame.right + 12
        draw_text(screen, info.label, (text_left, frame.top + 14), 18, TEXT, "semibold",
                  max_width=card.right - PAD - text_left)
        draw_text(screen, f"Column {col}", (text_left, frame.top + 36), 13, MUTED)
        draw_text(screen, f"Row {row}{self._fire_note(col, row)}", (text_left, frame.top + 54), 13, MUTED,
                  max_width=card.right - PAD + 6 - text_left)
        draw_paragraph(screen, info.description,
                       pygame.Rect(card.left + PAD, frame.bottom + 9, card.width - 2 * PAD, 36))
        self._draw_row(screen, card, card.bottom - 41, "Trees in cell", str(state.world.tree_count[row, col]))
        if terrain in VEGETATION and (state.fire.simulation.tick or state.fire.simulation.is_active):
            self._draw_row(screen, card, card.bottom - 19, "Fuel left", f"{state.fire.simulation.fuel[row, col] * 100:.0f}%")
        elif terrain in VEGETATION or terrain == Terrain.ROCK:
            self._draw_row(screen, card, card.bottom - 19, "Vegetation potential",
                           f"{state.world.vegetation[row, col] * 100:.0f}%")

    def _fire_note(self, col: int, row: int) -> str:
        """What the fire has done to a cell, or nothing if it is untouched."""
        simulation = self.app.state.fire.simulation
        state, house = simulation.state_at(col, row), simulation.damage.status_at(col, row)
        if house:  # INTACT is 0
            return f" · {house.label}"
        return "" if state in (FireState.UNBURNED, FireState.NON_FLAMMABLE) else f" · {state.label}"

    def _draw_simulation_bar(self, screen: pygame.Surface) -> None:
        """Status, tick counter and fire statistics; before the first fire a short explanation."""
        runner = self.app.state.fire
        stats, status = runner.simulation.statistics(), runner.status
        x, y = self.status_position
        editing = self.app.editor is not None
        draw_box(screen, (x, y - 4, 8, 8), PRIMARY if editing else STATUS_COLORS[status], 4)
        draw_text(screen, "Editing" if editing else status.value, (x + 14, y - 1), 13, TEXT, "semibold")
        self._draw_count(screen, (x + 102, y), "Tick", stats.tick)

        x, y = self.counts_position
        if stats.tick == 0 and stats.active == 0:
            draw_text(screen, EDITOR_HINT if editing else FIRE_HINT, (x, y - 1), 13, MUTED, max_width=FIRE_COUNTS_WIDTH)
            return
        for state, color, width in FIRE_COUNTS:
            draw_box(screen, (x, y - 3, 7, 7), color, 3)
            self._draw_count(screen, (x + 12, y), state.label, stats.cells[state])
            x += width
        hit = stats.houses[HouseStatus.DAMAGED] + stats.houses[HouseStatus.DESTROYED]
        self._draw_count(screen, (x, y), "Houses hit", hit)

    @staticmethod
    def _draw_count(screen: pygame.Surface, position: tuple[int, int], label: str, value: int) -> None:
        x, y = position
        right = draw_text(screen, label, (x, y - 1), 13, MUTED).right
        draw_text(screen, str(value), (right + 5, y - 1), 13, TEXT, "semibold")

    def _draw_scenario(self, screen: pygame.Surface) -> None:
        """Active environment and seed."""
        card, world = self.seed_card, self.app.state.world
        self._draw_card(screen, card, "Scenario")
        draw_text(screen, world.config.environment_label, (card.left + PAD, card.top + 42), 13, TEXT,
                  max_width=card.width - 2 * PAD)
        y = self.copy_seed.rect.centery - 1
        label = draw_text(screen, "Seed", (card.left + PAD, y), 13, MUTED)
        draw_text(screen, str(world.seed), (label.right + 8, y), 17, PRIMARY, "semibold",
                  max_width=self.copy_seed.rect.left - label.right - 16)

    def _draw_status_bar(self, screen: pygame.Surface) -> None:
        bar, app = self.layout.status, self.app
        color = WARNING if app.progress is not None else PRIMARY
        draw_box(screen, (bar.left + 14, bar.centery - 4, 8, 8), color, 4)
        draw_text(screen, app.status, (bar.left + 30, bar.centery - 1), 13, TEXT,
                  max_width=self.layout.viewport.left + 160)
        cell = app.hovered_cell
        world = app.state.world if app.state else None
        items = (
            ("Cursor", f"{cell[0]}, {cell[1]}" if cell else "outside map", 132),
            ("Zoom", f"{app.camera.zoom_percent:.0f}%", 92),
            ("Map", f"{world.cols} × {world.rows} cells" if world else "none", 142),
            ("FPS", f"{app.fps:.0f}", 58),
        )
        # Fixed column widths keep the text from jumping when numbers change.
        x = bar.right - 14
        for label, value, width in items:
            x -= width
            label_rect = draw_text(screen, label, (x, bar.centery - 1), 13, MUTED)
            draw_text(screen, value, (label_rect.right + 6, bar.centery - 1), 13, TEXT)
            x -= 14

    def _draw_progress(self, screen: pygame.Surface, fraction: float, label: str) -> None:
        view = self.layout.viewport
        veil = blank(*view.size)
        veil.fill((*BACKGROUND, 150))
        screen.blit(veil, view)
        card = pygame.Rect(0, 0, 330, 104)
        card.center = view.center
        draw_box(screen, card, PANEL, 12, BORDER)
        draw_text(screen, self.app.building, (card.left + 20, card.top + 27), 16, TEXT, "semibold")
        draw_text(screen, label, (card.left + 20, card.top + 52), 13, MUTED)
        track = pygame.Rect(card.left + 20, card.bottom - 28, card.width - 40, 6)
        draw_box(screen, track, BORDER, 3)
        draw_box(screen, (track.left, track.top, max(6, round(track.width * fraction)), 6), PRIMARY, 3)

    def _draw_tooltip(self, screen: pygame.Surface) -> None:
        widget = self._hover_widget
        if widget is None or widget.pressed or self._hover_time < TOOLTIP_DELAY:
            return
        width = font(13).size(widget.tooltip)[0] + 20
        box = pygame.Rect(0, 0, width, 28)
        box.midtop = (widget.rect.centerx, widget.rect.bottom + 8)
        if widget in self.simulation_widgets:  # at the bottom of the window there is more room above
            box.midbottom = (widget.rect.centerx, widget.rect.top - 8)
        box.clamp_ip(screen.get_rect().inflate(-12, -12))
        draw_box(screen, box, BACKGROUND, 6, BORDER)
        draw_text(screen, widget.tooltip, (box.left + 10, box.centery - 1), 13, TEXT)


def _legend_swatch(terrain: Terrain, sprites: SpriteLibrary) -> pygame.Surface:
    """Small illustration of a terrain type made with the same sprites as the map."""
    width, height, zoom = 34, 22, 2
    palette = sprites.palette
    grass = lerp_color(palette.grass_dark, palette.grass_light, 0.72)
    ground = {Terrain.DENSE_FOREST: palette.forest_floor, Terrain.WATER: (44, 116, 148),
              Terrain.FIREBREAK: lerp_color(palette.dirt, (112, 84, 58), 0.45),
              Terrain.SPARSE_FOREST: lerp_color(grass, palette.forest_floor, 0.35), Terrain.ROCK: palette.gravel, Terrain.ROAD: (92, 95, 99), Terrain.BRIDGE: (44, 116, 148)}
    canvas = pygame.Surface((width * zoom, height * zoom), pygame.SRCALPHA)
    canvas.fill(ground.get(terrain, grass))

    def put(sprite: pygame.Surface, x: float, y: float, scale: float) -> None:
        image = pygame.transform.smoothscale_by(sprite, scale)
        canvas.blit(image, image.get_rect(center=(x * zoom, y * zoom)))

    if terrain == Terrain.DENSE_FOREST:
        for x, y, kind in ((4, 5, 0), (14, 4, 3), (24, 6, 0), (32, 5, 1), (8, 16, 1), (19, 15, 0), (29, 17, 3)):
            put(sprites.trees[kind, 1, 1], x, y, 0.42)
    elif terrain == Terrain.SPARSE_FOREST:
        put(sprites.trees[0, 1, 1], 9, 11, 0.42)
        put(sprites.trees[1, 1, 2], 25, 11, 0.42)
    elif terrain == Terrain.BUSH:
        for x, y in ((9, 12), (17, 9), (25, 13)):
            put(sprites.bushes[1, 0], x, y, 0.6)
    elif terrain == Terrain.GRASS:
        for i, (x, y) in enumerate(((6, 7), (14, 15), (20, 6), (28, 14))):
            put(sprites.tufts[i], x, y, 1.1)
    elif terrain == Terrain.WATER:
        for x, y in ((5, 7), (17, 13), (8, 17), (22, 6)):
            pygame.draw.aalines(canvas, (176, 218, 220), False,
                                [((x + i) * zoom, (y + (i % 4 == 2)) * zoom) for i in range(0, 9, 2)])
    elif terrain == Terrain.ROCK:
        put(sprites.rocks[1, 0], 11, 11, 0.62)
        put(sprites.rocks[1, 2], 25, 12, 0.5)
    elif terrain in (Terrain.ROAD, Terrain.BRIDGE):
        if terrain == Terrain.BRIDGE:
            pygame.draw.rect(canvas, (104, 106, 108), (0, 5 * zoom, width * zoom, 12 * zoom))
            for y in (4, 16):
                pygame.draw.rect(canvas, (198, 186, 164), (0, y * zoom, width * zoom, 2 * zoom))
        for x in range(3, width, 11):
            pygame.draw.rect(canvas, (236, 204, 120), (x * zoom, 10 * zoom, 6 * zoom, 2 * zoom))
    elif terrain == Terrain.FIREBREAK:
        for y in (4, 9, 14, 19):
            pygame.draw.aalines(canvas, (92, 68, 48), False, [(x * zoom, (y + (x % 4 == 2)) * zoom) for x in range(2, 33, 2)])
    elif terrain == Terrain.BUILDING:
        pygame.draw.polygon(canvas, (204, 98, 72), [(x * zoom, y * zoom) for x, y in ((6, 3), (28, 3), (22, 9), (12, 9))])
        pygame.draw.polygon(canvas, (150, 68, 52), [(x * zoom, y * zoom) for x, y in ((12, 9), (22, 9), (28, 15), (6, 15))])
        pygame.draw.rect(canvas, (214, 202, 180), (7 * zoom, 15 * zoom, 20 * zoom, 4 * zoom))
    # Round the corners by keeping only what lies inside a rounded rectangle.
    mask = blank(*canvas.get_size())
    pygame.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=5 * zoom)
    canvas.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    return pygame.transform.smoothscale(canvas, (width, height))
