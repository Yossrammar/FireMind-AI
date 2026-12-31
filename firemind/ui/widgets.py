"""Interactive widgets: button, switch, slider, segmented choice, swatches,
dropdown and text field.

Each widget has a `rect` set by the layout, reacts in `handle` and paints in
`draw`. `glow` moves between 0 and 1 to fade hover effects in and out.
"""

from collections.abc import Callable

import pygame

from firemind.config import BACKGROUND, BORDER, MUTED, PANEL_HOVER, PRIMARY, SECONDARY, TEXT
from firemind.ui.icons import icon
from firemind.ui.theme import draw_box, draw_text, font
from firemind.utils.drawing import lerp_color


class Widget:
    def __init__(self, tooltip: str = ""):
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.tooltip = tooltip
        self.enabled = True
        self.pressed = False
        self.glow = 0.0

    def update(self, dt: float, mouse) -> None:
        target = 1.0 if self.enabled and (self.pressed or self.rect.collidepoint(mouse)) else 0.0
        step = dt * 8
        self.glow += max(-step, min(step, target - self.glow))

    @property
    def _tint(self) -> float:
        return round(self.glow * 8) / 8  # few distinct values keep the shape cache small

    def handle(self, event: pygame.event.Event) -> bool:
        """Return True when the widget used the event."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.pressed = self.enabled
            if self.pressed:
                self.on_press(event.pos)
            return True
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.pressed:
            self.pressed = False
            if self.rect.collidepoint(event.pos):
                self.on_click()
            return True
        return False

    def on_press(self, position) -> None: ...

    def on_click(self) -> None: ...


class Button(Widget):
    icon_size, gap, text_size = 18, 8, 14

    def __init__(self, icon_name: str, action: Callable[[], None], label: str = "",
                 tooltip: str = "", primary: bool = False):
        super().__init__(tooltip)
        self.icon_name, self.action, self.label, self.primary = icon_name, action, label, primary

    def on_click(self) -> None:
        self.action()

    def _colors(self) -> tuple:
        """Colours of the surface, the border and the text."""
        if self.primary:
            fill = lerp_color(PRIMARY, (120, 240, 204), self._tint * 0.6)
            border, ink = None, BACKGROUND
        else:
            fill = lerp_color(SECONDARY, PANEL_HOVER, self._tint)
            border = lerp_color(BORDER, PRIMARY, self._tint * 0.6)
            ink = TEXT
        return fill, border, ink

    def draw(self, surface: pygame.Surface) -> None:
        fill, border, ink = self._colors()
        if not self.enabled:
            fill, ink = lerp_color(fill, SECONDARY, 0.65), lerp_color(MUTED, SECONDARY, 0.4)
        rect = self.rect.move(0, 1) if self.pressed else self.rect
        draw_box(surface, rect, fill, 7, border)
        if not self.icon_name:
            draw_text(surface, self.label, (rect.centerx, rect.centery - 1), 14, ink, "semibold", "center")
            return
        picture = icon(self.icon_name, self.icon_size, ink)
        if not self.label:
            surface.blit(picture, picture.get_rect(center=rect.center))
            return
        x = rect.centerx - self.content_width // 2
        surface.blit(picture, (x, rect.centery - self.icon_size // 2))
        draw_text(surface, self.label, (x + self.icon_size + self.gap, rect.centery - 1), self.text_size, ink, "semibold")

    @property
    def content_width(self) -> int:
        """Icon and label."""
        return self.icon_size + self.gap + font(self.text_size, "semibold").size(self.label)[0]


class ToolButton(Button):
    """One of several buttons of which exactly one is active."""

    icon_size, gap, text_size = 16, 5, 13

    def __init__(self, icon_name: str, action: Callable[[], None], label: str, tooltip: str,
                 is_active: Callable[[], bool]):
        super().__init__(icon_name, action, label, tooltip)
        self.is_active = is_active

    def _colors(self) -> tuple:
        fill, border, ink = super()._colors()
        if self.is_active():
            fill, border = lerp_color(SECONDARY, PRIMARY, 0.24 + 0.08 * self._tint), PRIMARY
        return fill, border, ink if self.is_active() or self._tint else MUTED


class Switch(Widget):
    """A labelled on/off row. The value lives in the application state, not here."""

    def __init__(self, icon_name: str, label: str, read: Callable[[], bool], toggle: Callable[[], None],
                 tooltip: str = ""):
        super().__init__(tooltip)
        self.icon_name, self.label, self.read, self.toggle = icon_name, label, read, toggle
        self.slide = 0.0

    def on_click(self) -> None:
        self.toggle()

    def update(self, dt: float, mouse) -> None:
        super().update(dt, mouse)
        step = dt * 8
        self.slide += max(-step, min(step, float(self.read()) - self.slide))

    def draw(self, surface: pygame.Surface) -> None:
        ink = lerp_color(MUTED, TEXT, max(self._tint, float(self.read())))
        surface.blit(icon(self.icon_name, 18, ink), (self.rect.left, self.rect.centery - 9))
        draw_text(surface, self.label, (self.rect.left + 27, self.rect.centery - 1), 14, ink)
        slide = round(self.slide * 8) / 8
        track = pygame.Rect(0, 0, 38, 20)
        track.midright = self.rect.midright
        draw_box(surface, track, lerp_color(BORDER, PRIMARY, slide), 10)
        draw_box(surface, (track.left + 3 + round(18 * slide), track.top + 3, 14, 14), TEXT, 7)


class Slider(Widget):
    """Horizontal slider for a value between 0 and 1."""

    def __init__(self, read: Callable[[], float], change: Callable[[float], None], tooltip: str = ""):
        super().__init__(tooltip)
        self.read, self.change = read, change

    def on_press(self, position) -> None:
        self.change((position[0] - self.rect.left - 7) / max(1, self.rect.width - 14))

    def handle(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION and self.pressed:
            self.on_press(event.pos)
            return True
        return super().handle(event)

    def draw(self, surface: pygame.Surface) -> None:
        track = pygame.Rect(self.rect.left + 7, self.rect.centery - 2, self.rect.width - 14, 4)
        x = track.left + round(track.width * self.read())
        draw_box(surface, track, BORDER, 2)
        draw_box(surface, (track.left, track.top, x - track.left, 4), PRIMARY, 2)
        radius = 8 if self.glow > 0.5 else 7
        draw_box(surface, (x - radius, track.centery - radius, radius * 2, radius * 2), TEXT, radius)


class Segmented(Widget):
    """A row of options of which exactly one is active."""

    def __init__(self, options: list[tuple[object, str]], read: Callable[[], object],
                 change: Callable[[object], None], tooltip: str = ""):
        super().__init__(tooltip)
        self.options, self.read, self.change = options, read, change
        self.hovered = -1

    def _segment(self, index: int) -> pygame.Rect:
        """Rectangle of one option; rounding is shared so that no gaps appear."""
        width = self.rect.width / len(self.options)
        left, right = round(index * width), round((index + 1) * width)
        return pygame.Rect(self.rect.left + left, self.rect.top, right - left, self.rect.height)

    def _index_at(self, position) -> int:
        return next((i for i in range(len(self.options)) if self._segment(i).collidepoint(position)), -1)

    def update(self, dt: float, mouse) -> None:
        super().update(dt, mouse)
        self.hovered = self._index_at(mouse)

    @property
    def hovered_value(self):
        return self.options[self.hovered][0] if self.hovered >= 0 else None

    def on_press(self, position) -> None:
        self.change(self.options[self._index_at(position)][0])

    def draw(self, surface: pygame.Surface) -> None:
        draw_box(surface, self.rect, SECONDARY, 7, BORDER)
        for i, (value, label) in enumerate(self.options):
            segment = self._segment(i)
            active = value == self.read()
            if active:
                draw_box(surface, segment, lerp_color(SECONDARY, PRIMARY, 0.24), 7, PRIMARY)
            elif i == self.hovered and self.enabled:
                draw_box(surface, segment.inflate(-4, -4), PANEL_HOVER, 5)
            ink = TEXT if active else MUTED
            if not self.enabled:
                ink = lerp_color(MUTED, SECONDARY, 0.4)
            draw_text(surface, label, (segment.centerx, segment.centery - 1), 13, ink,
                      "semibold" if active else "regular", "center", max_width=segment.width - 8)


class Swatches(Segmented):
    """Like Segmented, but every option is a small picture."""

    def __init__(self, options: list[tuple[object, Callable[[tuple[int, int]], pygame.Surface]]],
                 read: Callable[[], object], change: Callable[[object], None]):
        super().__init__([(value, "") for value, _ in options], read, change)
        self.paint = dict(options)
        self._pictures: dict[tuple, pygame.Surface] = {}

    def draw(self, surface: pygame.Surface) -> None:
        for i, (value, _) in enumerate(self.options):
            box = self._segment(i).inflate(-6, -4)
            key = (value, box.size)
            if key not in self._pictures:
                self._pictures[key] = self.paint[value](box.size)
            if value == self.read() or i == self.hovered:
                draw_box(surface, box.inflate(6, 6), PRIMARY if value == self.read() else BORDER, 8)
                draw_box(surface, box.inflate(2, 2), BACKGROUND, 7)
            surface.blit(self._pictures[key], box)


class Dropdown(Widget):
    """A field that opens a list of options. Each option has a value, a label and a short hint.

    The owner draws the list last (`draw_list`) and, while it is open, sends all
    mouse events to `handle_list`, so the list behaves as the topmost layer.
    """

    ITEM = 29

    def __init__(self, options: list[tuple[object, str, str]], read: Callable[[], object],
                 change: Callable[[object], None], text: Callable[[], str]):
        super().__init__()
        self.options, self.read, self.change, self.text = options, read, change, text
        self.is_open = False
        self.hovered = -1

    def on_click(self) -> None:
        self.is_open = True

    def list_rect(self, bounds: pygame.Rect) -> pygame.Rect:
        """Below the field, moved up if it would leave the window."""
        rect = pygame.Rect(self.rect.left, self.rect.bottom + 4, self.rect.width, self.ITEM * len(self.options) + 10)
        return rect.clamp(bounds.inflate(-8, -8))

    def _index_at(self, position, bounds: pygame.Rect) -> int:
        area = self.list_rect(bounds)
        index = (position[1] - area.top - 5) // self.ITEM
        return index if area.collidepoint(position) and 0 <= index < len(self.options) else -1

    def handle_list(self, event: pygame.event.Event, bounds: pygame.Rect) -> None:
        if event.type == pygame.MOUSEMOTION:
            self.hovered = self._index_at(event.pos, bounds)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            index = self._index_at(event.pos, bounds)
            self.is_open = False
            self.hovered = -1
            if index >= 0:
                self.change(self.options[index][0])

    def draw(self, surface: pygame.Surface) -> None:
        fill = lerp_color(SECONDARY, PANEL_HOVER, self._tint * 0.6)
        draw_box(surface, self.rect, fill, 7, PRIMARY if self.is_open else lerp_color(BORDER, MUTED, self._tint * 0.5))
        draw_text(surface, self.text(), (self.rect.left + 11, self.rect.centery - 1), 14, TEXT, "semibold",
                  max_width=self.rect.width - 44)
        arrow = icon("chevron", 16, MUTED)
        surface.blit(arrow, arrow.get_rect(midright=(self.rect.right - 10, self.rect.centery)))

    def draw_list(self, surface: pygame.Surface, bounds: pygame.Rect) -> None:
        area = self.list_rect(bounds)
        draw_box(surface, area.move(0, 3).inflate(4, 4), BACKGROUND, 10)
        draw_box(surface, area, SECONDARY, 8, BORDER)
        for i, (value, label, hint) in enumerate(self.options):
            row = pygame.Rect(area.left + 5, area.top + 5 + i * self.ITEM, area.width - 10, self.ITEM)
            active = value == self.read()
            if i == self.hovered:
                draw_box(surface, row, PANEL_HOVER, 5)
            hint_width = draw_text(surface, hint, (row.right - 9, row.centery - 1), 13, MUTED, anchor="midright").width
            draw_text(surface, label, (row.left + 9, row.centery - 1), 14, PRIMARY if active else TEXT,
                      "semibold" if active else "regular", max_width=row.width - hint_width - 26)


class TextField(Widget):
    """Single-line text input. `accepts` decides which characters may be typed."""

    def __init__(self, placeholder: str, max_length: int, accepts: Callable[[str], bool] = str.isprintable,
                 on_change: Callable[[], None] = lambda: None):
        super().__init__()
        self.placeholder, self.max_length, self.accepts, self.on_change = placeholder, max_length, accepts, on_change
        self.text = ""
        self.cursor = 0
        self.focused = False
        self._blink = 0.0

    def set_text(self, text: str) -> None:
        self.text = text
        self.cursor = len(text)

    def on_press(self, position) -> None:
        """Put the cursor at the character closest to the mouse."""
        self.focused, self._blink = True, 0.0
        x = position[0] - self.rect.left - 11
        self.cursor = min(range(len(self.text) + 1), key=lambda i: abs(font(14).size(self.text[:i])[0] - x))

    def type(self, text: str) -> None:
        for character in text:
            if len(self.text) < self.max_length and self.accepts(character):
                self.text = self.text[:self.cursor] + character + self.text[self.cursor:]
                self.cursor += 1
        self._blink = 0.0
        self.on_change()

    def press_key(self, key: int) -> None:
        self._blink = 0.0
        if key == pygame.K_BACKSPACE and self.cursor:
            self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1
            self.on_change()
        elif key == pygame.K_DELETE:
            self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]
            self.on_change()
        elif key == pygame.K_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif key == pygame.K_RIGHT:
            self.cursor = min(len(self.text), self.cursor + 1)
        elif key == pygame.K_HOME:
            self.cursor = 0
        elif key == pygame.K_END:
            self.cursor = len(self.text)

    def update(self, dt: float, mouse) -> None:
        super().update(dt, mouse)
        self._blink = (self._blink + dt) % 1.0

    def draw(self, surface: pygame.Surface) -> None:
        border = PRIMARY if self.focused else lerp_color(BORDER, MUTED, self._tint * 0.5)
        draw_box(surface, self.rect, SECONDARY, 7, border)
        left, y = self.rect.left + 11, self.rect.centery - 1
        width = self.rect.width - 22
        if self.text:
            draw_text(surface, self.text, (left, y), 14, TEXT, max_width=width)
        else:
            draw_text(surface, self.placeholder, (left, y), 14, lerp_color(SECONDARY, MUTED, 0.75), max_width=width)
        if self.focused and self._blink < 0.55:
            x = left + min(font(14).size(self.text[:self.cursor])[0], width)
            pygame.draw.line(surface, TEXT, (x, self.rect.top + 8), (x, self.rect.bottom - 9))
