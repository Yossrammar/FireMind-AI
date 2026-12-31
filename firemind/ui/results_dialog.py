"""Summary that appears when a fire has gone out. All numbers come from live_statistics()."""

from collections.abc import Callable

import pygame

from firemind.config import BORDER, FIRE, MUTED, PRIMARY, SECONDARY, TEXT
from firemind.simulation.live_statistics import LiveStatistics
from firemind.ui.dialog import PAD, Dialog
from firemind.ui.theme import draw_box, draw_text
from firemind.ui.widgets import Button
from firemind.utils.drawing import lerp_color


class ResultsDialog(Dialog):
    size = 480, 392

    def __init__(self, on_restart: Callable[[], None], on_new_map: Callable[[], None]):
        super().__init__()
        self.title = "The fire is out"
        self.statistics: LiveStatistics | None = None
        self.weather = ""
        self.new_map = Button("new_map", lambda: self._leave(on_new_map), "New Map")
        self.inspect = Button("inspect", self.close, "Inspect")
        self.restart = Button("reset_fire", lambda: self._leave(on_restart), "Restart", primary=True)
        self.widgets = (self.new_map, self.inspect, self.restart)

    def _leave(self, action: Callable[[], None]) -> None:
        self.close()
        action()

    def open(self, statistics: LiveStatistics, weather: str) -> None:
        self.statistics, self.weather = statistics, weather
        self.is_open = True

    def confirm(self) -> None:
        self.close()  # Enter keeps everything: look at the aftermath

    def place_widgets(self) -> None:
        width, y = (self.rect.width - 2 * PAD - 16) // 3, self.rect.bottom - 18 - 36
        for i, button in enumerate(self.widgets):
            button.rect = pygame.Rect(self.rect.left + PAD + i * (width + 8), y, width, 36)

    def draw_content(self, screen: pygame.Surface) -> None:
        stats, left, right = self.statistics, self.rect.left + PAD, self.rect.right - PAD
        draw_text(screen, f"After {stats.tick} ticks, {stats.elapsed_time} of simulated time  ·  {self.weather}",
                  (left, self.rect.top + 58), 13, MUTED, max_width=right - left)
        # The burned share of everything that could burn.
        draw_text(screen, "Burned area", (left, self.rect.top + 90), 14, TEXT)
        draw_text(screen, f"{stats.burned_share * 100:.1f}%", (right, self.rect.top + 89), 18, FIRE, "bold", "midright")
        bar = pygame.Rect(left, self.rect.top + 106, right - left, 10)
        draw_box(screen, bar, lerp_color(SECONDARY, PRIMARY, 0.45), 5)
        burned = round(bar.width * stats.burned_share)
        if burned:
            draw_box(screen, (bar.left, bar.top, max(burned, 10), bar.height), FIRE, 5)

        columns = right - 96, right
        y = self.rect.top + 142
        for x, text in zip(columns, ("Before", "After")):
            draw_text(screen, text, (x, y), 13, MUTED, anchor="midright")
        pygame.draw.line(screen, BORDER, (left, y + 13), (right, y + 13))
        rows = (("Trees", f"{stats.trees_at_start:,}", f"{stats.trees_remaining:,}"),
                ("Forest cover", f"{stats.forest_at_start * 100:.1f}%", f"{stats.forest_remaining * 100:.1f}%"),
                ("Buildings standing", str(stats.buildings), str(stats.buildings_remaining)),
                ("Buildings damaged or destroyed", "", str(stats.buildings_affected)),
                ("Burned cells", "", f"{stats.burned_cells:,} of {stats.combustible_cells:,}"),
                ("Firebreak cells", "", str(stats.firebreak_cells)))
        for i, (label, before, after) in enumerate(rows):
            y = self.rect.top + 170 + 26 * i
            draw_text(screen, label, (left, y), 14, MUTED)
            draw_text(screen, before, (columns[0], y), 14, TEXT, anchor="midright")
            draw_text(screen, after, (columns[1], y), 14, TEXT, "semibold", "midright")
