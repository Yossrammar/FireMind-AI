"""The card with three pages in the right sidebar: statistics of the map, the fire, and the weather controls."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pygame

from firemind.config import BACKGROUND, BORDER, MUTED, PANEL, PANEL_HOVER, PRIMARY, SECONDARY, TEXT, WARNING
from firemind.simulation.weather import (HUMIDITY_LIMITS, TEMPERATURE_LIMITS, WEATHER_PRESETS, WIND_SPEED_LIMITS, Weather,
                                         WindDirection, preset_name)
from firemind.ui.theme import draw_box, draw_text
from firemind.ui.widgets import Dropdown, Segmented, Slider, Widget
from firemind.utils.drawing import blank, lerp_color, shrink
from firemind.world.terrain import TERRAIN_INFO, Terrain

if TYPE_CHECKING:
    from firemind.app import App

PAD = 14
MAP, FIRE, WEATHER = "Map", "Fire", "Weather"
DEFAULT_WIND_SPEED = 20  # when a direction is chosen while it is calm


class Compass(Widget):
    """Eight directions around "calm". The wind comes from the chosen side; the arrow shows where it blows."""

    def __init__(self, app: App):
        super().__init__("Where the wind comes from. Click the middle for calm")
        self.app = app

    def _places(self) -> dict[WindDirection, tuple[float, float]]:
        radius = self.rect.width / 2 - 11
        return {direction: (self.rect.centerx - direction.vector[0] * radius, self.rect.centery - direction.vector[1] * radius)
                for direction in WindDirection}

    def _nearest(self, position) -> WindDirection:
        return min(self._places().items(), key=lambda item: pygame.Vector2(item[1]).distance_to(position))[0]

    def on_press(self, position) -> None:
        self.app.change_wind(self._nearest(position))

    def draw(self, surface: pygame.Surface) -> None:
        weather, centre, radius = self.app.state.weather, self.rect.center, self.rect.width // 2
        draw_box(surface, self.rect, SECONDARY, radius, BORDER)
        mouse = self.app.mouse if self.glow > 0 else None
        hovered = self._nearest(mouse) if mouse and self.rect.collidepoint(mouse) else None
        active = WindDirection.CALM if weather.is_calm else weather.wind
        for direction, (x, y) in self._places().items():
            if direction is WindDirection.CALM:
                continue
            if direction in (active, hovered):
                fill = lerp_color(SECONDARY, PRIMARY, 0.24) if direction is active else PANEL_HOVER
                draw_box(surface, (x - 10, y - 9, 20, 18), fill, 6, PRIMARY if direction is active else None)
            draw_text(surface, direction.name, (x, y - 1), 13 if len(direction.name) == 1 else 11,
                      TEXT if direction is active else MUTED, "semibold", "center")
        if weather.is_calm:
            draw_box(surface, (centre[0] - 4, centre[1] - 4, 8, 8), PRIMARY, 4)
        else:
            picture = wind_arrow(weather.wind, 40, PRIMARY)
            surface.blit(picture, picture.get_rect(center=centre))


class InformationCard:
    def __init__(self, app: App):
        self.app = app
        self.page = MAP
        self._was_burning = False
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.tabs = Segmented([(page, page) for page in (MAP, FIRE, WEATHER)], lambda: self.page, self.show)
        presets = [(name, name, f"{weather.temperature} °C, {weather.humidity}%") for name, weather in WEATHER_PRESETS.items()]
        self.preset = Dropdown(presets, lambda: preset_name(app.state.weather), lambda name: app.set_weather(WEATHER_PRESETS[name]),
                               lambda: preset_name(app.state.weather))
        self.compass = Compass(app)
        self.wind = self._slider("wind_speed", WIND_SPEED_LIMITS, "Wind speed")
        self.temperature = self._slider("temperature", TEMPERATURE_LIMITS, "Warm air makes ignition more likely")
        self.humidity = self._slider("humidity", HUMIDITY_LIMITS, "Humid air makes ignition less likely")
        self.weather_widgets = [self.preset, self.compass, self.wind, self.temperature, self.humidity]

    def _slider(self, name: str, limits: tuple[int, int], tooltip: str) -> Slider:
        low, high = limits

        def change(share: float) -> None:
            value = round(low + min(max(share, 0.0), 1.0) * (high - low))
            self.app.set_weather(replace(self.app.state.weather, **{name: value}))

        return Slider(lambda: (getattr(self.app.state.weather, name) - low) / (high - low), change, tooltip)

    def show(self, page: str) -> None:
        self.page = page
        self.preset.is_open = False
        for widget in self.weather_widgets:
            widget.pressed = False

    @property
    def widgets(self) -> list[Widget]:
        """Only the widgets that are visible now."""
        if self.app.state is None:
            return []
        return [self.tabs, *(self.weather_widgets if self.page == WEATHER else ())]

    def resize(self, rect: pygame.Rect) -> None:
        self.rect = rect
        left, width = rect.left + PAD, rect.width - 2 * PAD
        self.tabs.rect = pygame.Rect(left, rect.top + 9, width, 28)
        self.preset.rect = pygame.Rect(left, rect.top + 45, width, 30)
        self.compass.rect = pygame.Rect(left, rect.top + 84, 94, 94)
        self.wind.rect = pygame.Rect(left + 106, rect.top + 150, width - 106, 20)
        self.temperature.rect = pygame.Rect(left, rect.top + 200, width, 18)
        self.humidity.rect = pygame.Rect(left, rect.top + 243, width, 18)

    def update(self) -> None:
        """When a fire starts, its numbers become more interesting than those of the map."""
        burning = self.app.state is not None and self.app.state.fire.simulation.is_active
        if burning and not self._was_burning and self.page == MAP:
            self.show(FIRE)
        self._was_burning = burning

    # --- Drawing ------------------------------------------------------------------------
    def draw(self, screen: pygame.Surface) -> None:
        draw_box(screen, self.rect, PANEL, 10, BORDER)
        {MAP: self._draw_map, FIRE: self._draw_fire, WEATHER: self._draw_weather}[self.page](screen)

    def _row(self, screen: pygame.Surface, y: float, label: str, value: str, start: str = "", size: int = 14) -> None:
        """Label, value at the start (only on the page of the fire) and present value."""
        rect = self.rect
        left_end = draw_text(screen, value, (rect.right - PAD, y), size, TEXT, "semibold", "midright").left
        if start:
            left_end = draw_text(screen, start, (rect.right - PAD - 56, y), size, MUTED, anchor="midright").left
        draw_text(screen, label, (rect.left + PAD, y), 13, MUTED, max_width=left_end - rect.left - PAD - 6)

    def _draw_map(self, screen: pygame.Surface) -> None:
        stats, rect = self.app.state.statistics, self.rect
        # Composition bar: the width of each colour is its share of all cells.
        bar = pygame.Rect(rect.left + PAD, rect.top + 46, rect.width - 2 * PAD, 10)
        done = 0
        for terrain in Terrain:
            start = bar.left + round(bar.width * done / stats.total_cells)
            done += stats.cells[terrain]
            end = bar.left + round(bar.width * done / stats.total_cells)
            screen.fill(TERRAIN_INFO[terrain].color, (start, bar.top, end - start, bar.height))
        rows = (("Total trees", f"{stats.trees:,}"), ("Forest cover", f"{stats.forest_cover * 100:.1f}%"),
                ("Dense forest cells", f"{stats.cells[Terrain.DENSE_FOREST]:,}"),
                ("Sparse forest cells", f"{stats.cells[Terrain.SPARSE_FOREST]:,}"),
                ("Water cells", f"{stats.cells[Terrain.WATER]:,}"), ("Rock cells", f"{stats.cells[Terrain.ROCK]:,}"),
                ("Buildings", str(stats.buildings)), ("Road cells (with bridge)", f"{stats.road_cells:,}"),
                ("Firebreak cells", str(stats.cells[Terrain.FIREBREAK])))
        for i, (label, value) in enumerate(rows):
            self._row(screen, rect.top + 72 + (rect.height - 84) / len(rows) * i, label, value)

    def _draw_fire(self, screen: pygame.Surface) -> None:
        live, rect = self.app.state.live, self.rect
        for x, text in ((rect.right - PAD - 56, "Start"), (rect.right - PAD, "Now")):
            draw_text(screen, text, (x, rect.top + 49), 12, MUTED, anchor="midright")
        rows = (("Trees", f"{live.trees_remaining:,}", f"{live.trees_at_start:,}"),
                ("Forest cover", f"{live.forest_remaining * 100:.1f}%", f"{live.forest_at_start * 100:.1f}%"),
                ("Buildings", str(live.buildings_remaining), str(live.buildings)),
                ("Buildings affected", str(live.buildings_affected)), ("Burned trees", f"{live.trees_burned:,}"),
                ("Burning cells", f"{live.burning_cells:,}"), ("Burned cells", f"{live.burned_cells:,}"),
                ("Burned area", f"{live.burned_share * 100:.1f}%"), ("Firebreak cells", str(live.firebreak_cells)),
                ("Spread rate", f"{live.spread_rate:.1f} cells/tick"), ("Time", live.elapsed_time))
        for i, row in enumerate(rows):
            self._row(screen, rect.top + 68 + (rect.height - 76) / len(rows) * i, *row, size=13)

    def _draw_weather(self, screen: pygame.Surface) -> None:
        weather, rect = self.app.state.weather, self.rect
        x = rect.left + PAD + 106
        draw_text(screen, "Wind from", (x, rect.top + 96), 13, MUTED)
        name = "Calm" if weather.is_calm else weather.wind.label.capitalize()
        draw_text(screen, name, (x, rect.top + 115), 14, TEXT, "semibold", max_width=rect.right - PAD - x + 4)
        draw_text(screen, f"{0 if weather.is_calm else weather.wind_speed} km/h", (x, rect.top + 135), 14, TEXT, "semibold")
        self._row(screen, rect.top + 191, "Temperature", f"{weather.temperature} °C")
        self._row(screen, rect.top + 234, "Humidity", f"{weather.humidity}%")


def wind_arrow(direction: WindDirection, size: int, color) -> pygame.Surface:
    """Arrow that points where the wind blows to."""
    scale, (dx, dy) = 4, direction.vector
    canvas = blank(size * scale, size * scale, color)
    centre, along = pygame.Vector2(size * scale / 2), pygame.Vector2(dx, dy) * size * scale
    side = along.rotate(90)
    pygame.draw.line(canvas, color, centre - along * 0.40, centre + along * 0.18, round(size * scale * 0.11))
    pygame.draw.polygon(canvas, color, (centre + along * 0.46, centre + along * 0.06 + side * 0.24,
                                        centre + along * 0.06 - side * 0.24))
    return shrink(canvas, scale)


def draw_weather_badge(screen: pygame.Surface, viewport: pygame.Rect, weather: Weather) -> None:
    """Wind, temperature and humidity in the corner of the map, so that they are always visible."""
    box = pygame.Rect(viewport.right - 10 - 158, viewport.top + 10, 158, 44)
    draw_box(screen, box, BACKGROUND, 9, BORDER)
    centre = box.left + 24, box.centery
    draw_box(screen, (centre[0] - 16, centre[1] - 16, 32, 32), PANEL, 16, BORDER)
    if weather.is_calm:
        draw_box(screen, (centre[0] - 3, centre[1] - 3, 6, 6), MUTED, 3)
    else:
        picture = wind_arrow(weather.wind, 26, WARNING if weather.wind_speed >= 40 else PRIMARY)
        screen.blit(picture, picture.get_rect(center=centre))
    wind = "Calm" if weather.is_calm else f"{weather.wind.name}  {weather.wind_speed} km/h"
    draw_text(screen, wind, (box.left + 50, box.top + 14), 13, TEXT, "semibold")
    draw_text(screen, f"{weather.temperature} °C  ·  {weather.humidity}%", (box.left + 50, box.top + 30), 13, MUTED)
