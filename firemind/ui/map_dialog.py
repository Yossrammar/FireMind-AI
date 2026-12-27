"""The "New Map" dialog: edits a copy of the map settings.

Nothing outside the dialog changes until "Generate Map" is pressed. All rules
about valid values live in MapConfig; the dialog only shows their messages.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import pygame

from firemind.config import BACKGROUND, BORDER, CRITICAL, MUTED, PANEL, PRIMARY, TEXT
from firemind.rendering.palettes import PALETTES
from firemind.ui.theme import draw_box, draw_paragraph, draw_text
from firemind.ui.widgets import Button, Dropdown, Segmented, Slider, Swatches, TextField, Widget
from firemind.utils.drawing import blank, lerp_color, shrink
from firemind.world.environment import PRESETS, Environment
from firemind.world.map_config import (LABELS, LIMITS, MAX_NAME_LENGTH, MAX_SEED, MapConfig, MapSize, Origin,
                                       preset_config, random_config, random_seed)

WIDTH = 620
HEADER, FOOTER = 52, 92
PAD = 24               # space between the dialog border and its content
SECTION_TITLE = 32
ROW_RANGE = (34, 40)   # rows move closer together when the window is low
SECTION_GAP = 10
LABEL_WIDTH = 218
WINDOW_MARGIN = 10     # smallest space between dialog and window border
SCROLL_STEP = 48
OPEN_SECONDS = 0.14


@dataclass(frozen=True)
class Row:
    label: str
    hint: str | Callable[[], str]
    widgets: tuple[Widget, ...]
    value: Callable[[], str] | None = None  # text shown to the right of a slider


class MapDialog:
    def __init__(self, on_generate: Callable[[int | None, MapConfig], None]):
        self.on_generate = on_generate
        self.is_open = False
        self.draft = MapConfig()
        self.error = ""       # problem reported by the generator
        self.scroll = 0
        self._opening = 0.0   # 0..1 progress of the fade-in
        self._veil: pygame.Surface | None = None
        self._drag_scrollbar = False

        self.name = TextField("Automatic", MAX_NAME_LENGTH, on_change=self._edited)
        self.seed = TextField("Random", len(str(MAX_SEED)), lambda c: c in "0123456789", self._edited)
        self.random_seed = Button("dice", self._new_seed, "Random seed")
        self.size = Segmented([(size, f"{size.label}  {size.cols}×{size.rows}") for size in MapSize],
                              lambda: self.draft.size, lambda size: self._set("size", size))
        choices = [(environment, environment.label, "{}\u2013{}% forest".format(
            PRESETS[environment].settings["forest_density"][0], PRESETS[environment].settings["forest_density"][2]))
            for environment in Environment]
        choices += [(Origin.RANDOM, "Random", "random settings"), (Origin.CUSTOM, "Custom", "your own settings")]
        self.environment = Dropdown(choices, self._active_choice, self._choose, self._choice_label)
        self.landscape = Swatches([(environment, partial(_paint_swatch, environment)) for environment in Environment],
                                  lambda: self.draft.environment, self._set_landscape)
        self.sections = (
            ("General", (Row("Scenario name", "optional", (self.name,)),
                         Row("Map size", "columns × rows", (self.size,)),
                         Row("Scenario seed", "optional", (self.seed, self.random_seed)),
                         Row("Environment", "preset", (self.environment,)),
                         Row("Landscape", self._landscape_hint, (self.landscape,)))),
            ("Environment", (self._slider_row("forest_density", "of plantable land"),
                             self._slider_row("dense_share", "of the forest"),
                             self._slider_row("rock_density", "of plantable land"),
                             self._slider_row("bush_density", "of open land"))),
            ("Infrastructure", tuple(self._number_row(field) for field in ("villages", "rivers", "roads"))),
        )
        self.restore = Button("", self._restore_defaults, "Restore Defaults")
        self.randomize = Button("dice", self._randomize, "Randomize")
        self.cancel = Button("", self.close, "Cancel")
        self.generate = Button("", self._generate, "Generate Map", primary=True)
        self.footer_widgets = (self.restore, self.randomize, self.cancel, self.generate)
        self.body_widgets = tuple(w for _, rows in self.sections for row in rows for w in row.widgets)
        self.resize(1600, 900)

    # --- Construction helpers -----------------------------------------------------
    def _slider_row(self, field: str, hint: str) -> Row:
        low, high = LIMITS[field]
        slider = Slider(lambda: (getattr(self.draft, field) - low) / (high - low),
                        lambda t: self._set(field, round(low + min(max(t, 0.0), 1.0) * (high - low))))
        return Row(LABELS[field], hint, (slider,), lambda: f"{getattr(self.draft, field)}%")

    def _number_row(self, field: str) -> Row:
        low, high = LIMITS[field]
        choice = Segmented([(n, str(n)) for n in range(low, high + 1)],
                           lambda: getattr(self.draft, field), lambda n: self._set(field, n))
        return Row(LABELS[field], "", (choice,))

    # --- Values -------------------------------------------------------------------
    @property
    def config(self) -> MapConfig:
        return replace(self.draft, name=self.name.text.strip())

    @property
    def message(self) -> str:
        """The first problem of the current settings, or the last generator error."""
        problems = self.config.problems()
        return problems[0] if problems else self.error

    def _edited(self) -> None:
        self.error = ""

    def _set(self, field: str, value) -> None:
        """Change one setting. Changing a value that belongs to the preset makes the map Custom."""
        if value == getattr(self.draft, field):
            return
        origin = Origin.CUSTOM if field in LIMITS else self.draft.origin
        self.draft = replace(self.draft, **{field: value, "origin": origin})
        self._edited()

    # The Environment list shows every preset plus "Random" and "Custom".
    def _active_choice(self) -> Environment | Origin:
        return self.draft.environment if self.draft.origin is Origin.PRESET else self.draft.origin

    def _choice_label(self) -> str:
        return self.draft.environment.label if self.draft.origin is Origin.PRESET else self.draft.origin.value

    def _choose(self, choice: Environment | Origin) -> None:
        if choice is Origin.RANDOM:
            self._randomize()
        elif choice is Origin.CUSTOM:  # keep all values and colours, ready to be edited
            self.draft = replace(self.draft, origin=Origin.CUSTOM)
        else:
            self.draft = preset_config(choice, self.draft.size)
        self._edited()

    def _set_landscape(self, environment: Environment) -> None:
        """Change only the colours and plants; the numeric settings stay."""
        if environment is not self.draft.environment:
            self.draft = replace(self.draft, environment=environment, origin=Origin.CUSTOM)
            self._edited()

    def _landscape_hint(self) -> str:
        return (self.landscape.hovered_value or self.draft.environment).label

    def _new_seed(self) -> None:
        self.seed.set_text(str(random_seed()))
        self._edited()

    def _restore_defaults(self) -> None:
        self.draft = MapConfig()
        self.name.set_text("")
        self.seed.set_text("")
        self._edited()

    def _randomize(self) -> None:
        """New size, environment, settings and seed; the name typed by the user is kept."""
        self.draft = random_config()
        self._new_seed()

    # --- Opening and closing --------------------------------------------------------
    def open(self, config: MapConfig, seed: int | None = None, error: str = "") -> None:
        """Start from `config`. Name and seed stay empty unless a failed attempt is reopened."""
        self.draft = replace(config, name="")
        self.name.set_text(config.name if error else "")
        self.seed.set_text("" if seed is None else str(seed))
        self.error = error
        self.scroll = 0
        self._opening = 0.0
        self.is_open = True
        self._focus(None)
        self._place_widgets()
        pygame.key.set_repeat(350, 35)  # holding Backspace deletes several characters

    def close(self) -> None:
        self.is_open = False
        self._drag_scrollbar = False
        self.environment.is_open = False
        for widget in self.body_widgets + self.footer_widgets:
            widget.pressed = False
        self._focus(None)
        pygame.key.set_repeat()

    def _generate(self) -> None:
        config = self.config
        if config.problems():
            return
        self.close()
        self.on_generate(int(self.seed.text) if self.seed.text else None, config)

    # --- Layout -------------------------------------------------------------------
    def resize(self, width: int, height: int) -> None:
        rows = sum(len(rows) for _, rows in self.sections)
        fixed = (SECTION_TITLE + SECTION_GAP) * len(self.sections)
        available = height - 2 * WINDOW_MARGIN - HEADER - FOOTER - fixed
        self.row = min(max(available // rows, ROW_RANGE[0]), ROW_RANGE[1])
        self.content_height = fixed + rows * self.row
        self.window = pygame.Rect(0, 0, width, height)
        self.environment.is_open = False
        wanted = HEADER + self.content_height + FOOTER
        self.rect = pygame.Rect(0, 0, min(WIDTH, width - 2 * WINDOW_MARGIN), min(wanted, height - 2 * WINDOW_MARGIN))
        self.rect.center = (width // 2, height // 2)
        self.body = pygame.Rect(self.rect.left + 1, self.rect.top + HEADER, self.rect.width - 2,
                                max(0, self.rect.height - HEADER - FOOTER))
        self._veil = blank(width, height)
        self._veil.fill((*lerp_color(BACKGROUND, (0, 0, 0), 0.35), 175))

        y = self.rect.bottom - 16 - 34
        self.restore.rect = pygame.Rect(self.rect.left + PAD, y, 140, 34)
        self.randomize.rect = pygame.Rect(self.restore.rect.right + 8, y, 124, 34)
        self.generate.rect = pygame.Rect(self.rect.right - PAD - 132, y, 132, 34)
        self.cancel.rect = pygame.Rect(self.generate.rect.left - 8 - 84, y, 84, 34)
        self._place_widgets()

    @property
    def max_scroll(self) -> int:
        return max(0, self.content_height - self.body.height)

    def _rows(self):
        """Yield (y of the section title or None, title, row, centre y of the row)."""
        y = self.body.top - self.scroll
        for title, rows in self.sections:
            for i, row in enumerate(rows):
                yield (y if i == 0 else None), title, row, y + SECTION_TITLE + self.row * i + self.row // 2
            y += SECTION_TITLE + self.row * len(rows) + SECTION_GAP

    def _place_widgets(self) -> None:
        self.scroll = min(max(self.scroll, 0), self.max_scroll)
        left, right = self.rect.left + PAD + LABEL_WIDTH, self.rect.right - PAD
        height = min(32, self.row - 5)
        for _, _, row, middle in self._rows():
            area = pygame.Rect(left, middle - height // 2, right - left, height)
            if row.value:                   # slider: leave room for its value
                area.width -= 48
            elif len(row.widgets) == 2:     # text field with a button
                button = pygame.Rect(right - 136, area.top, 136, height)
                row.widgets[1].rect = button
                area.width -= button.width + 8
            row.widgets[0].rect = area

    def _scroll_track(self) -> pygame.Rect:
        return pygame.Rect(self.rect.right - 13, self.body.top + 4, 6, self.body.height - 8)

    def _scroll_thumb(self) -> pygame.Rect:
        track = self._scroll_track()
        height = max(28, round(track.height * self.body.height / self.content_height))
        top = track.top + round((track.height - height) * self.scroll / max(1, self.max_scroll))
        return pygame.Rect(track.left, top, track.width, height)

    # --- Input ----------------------------------------------------------------------
    def _focus(self, field: TextField | None) -> None:
        for other in (self.name, self.seed):
            other.focused = other is field

    def _focused_field(self) -> TextField | None:
        return next((field for field in (self.name, self.seed) if field.focused), None)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            self._handle_key(event.key)
        elif event.type == pygame.TEXTINPUT and self._focused_field():
            self._focused_field().type(event.text)
        elif self.environment.is_open:  # the list lies on top of everything else
            self.environment.handle_list(event, self.window)
        elif event.type == pygame.MOUSEWHEEL:
            self.scroll -= event.y * SCROLL_STEP
            self._place_widgets()
        elif event.type == pygame.MOUSEMOTION and self._drag_scrollbar:
            free = self._scroll_track().height - self._scroll_thumb().height
            self.scroll = round(self._drag_origin + (event.pos[1] - self._drag_from) * self.max_scroll / max(1, free))
            self._place_widgets()
        elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
            self._handle_mouse(event)

    def _handle_key(self, key: int) -> None:
        field = self._focused_field()
        if key == pygame.K_ESCAPE and self.environment.is_open:
            self.environment.is_open = False
        elif key == pygame.K_ESCAPE:
            self.close()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._generate()
        elif key == pygame.K_TAB:
            self._focus(self.seed if field is self.name else self.name)
            self.scroll = 0  # both fields are in the first section
            self._place_widgets()
        elif field:
            field.press_key(key)

    def _handle_mouse(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN:
            self._focus(None)
            if event.button == 1 and self.max_scroll and self._scroll_thumb().inflate(8, 0).collidepoint(event.pos):
                self._drag_scrollbar = True
                self._drag_from, self._drag_origin = event.pos[1], self.scroll
                return
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._drag_scrollbar = False
        # Settings that are scrolled out of view must not react to a new click.
        in_body = event.type != pygame.MOUSEBUTTONDOWN or self.body.collidepoint(event.pos)
        for widget in self.footer_widgets + (self.body_widgets if in_body else ()):
            if widget.handle(event):
                return

    def update(self, dt: float, mouse) -> None:
        if not self.is_open:
            return
        self._opening = min(1.0, self._opening + dt / OPEN_SECONDS)
        self.generate.enabled = not self.config.problems()
        if self.environment.is_open:
            mouse = (-1, -1)  # no hover effects below the open list
        for widget in self.footer_widgets:
            widget.update(dt, mouse)
        inside = mouse if self.body.collidepoint(mouse) else (-1, -1)
        for widget in self.body_widgets:
            widget.update(dt, inside)

    # --- Drawing ----------------------------------------------------------------------
    def draw(self, screen: pygame.Surface) -> None:
        if not self.is_open:
            return
        if self._opening >= 1.0:
            self._draw_dialog(screen)
            return
        layer = screen.copy()  # fade in: blend the finished dialog over the current picture
        self._draw_dialog(layer)
        layer.set_alpha(round(255 * self._opening))
        screen.blit(layer, (0, 0))

    def _draw_dialog(self, screen: pygame.Surface) -> None:
        screen.blit(self._veil, (0, 0))
        draw_box(screen, self.rect, PANEL, 12, BORDER)
        left, right = self.rect.left + PAD, self.rect.right - PAD
        draw_text(screen, "New map", (left, self.rect.top + 26), 19, TEXT, "semibold")
        pygame.draw.line(screen, BORDER, (self.rect.left + 1, self.body.top - 1), (self.rect.right - 2, self.body.top - 1))
        pygame.draw.line(screen, BORDER, (self.rect.left + 1, self.body.bottom), (self.rect.right - 2, self.body.bottom))

        screen.set_clip(self.body)
        for title_y, title, row, middle in self._rows():
            if title_y is not None:
                draw_text(screen, title, (left, title_y + 20), 13, PRIMARY, "semibold")
            label = draw_text(screen, row.label, (left, middle - 1), 14, TEXT)
            hint = row.hint if isinstance(row.hint, str) else row.hint()
            if hint:
                draw_text(screen, hint, (label.right + 7, middle - 1), 13, MUTED,
                          max_width=left + LABEL_WIDTH - label.right - 12)
            for widget in row.widgets:
                widget.draw(screen)
            if row.value:
                draw_text(screen, row.value(), (right, middle - 1), 14, TEXT, "semibold", "midright")
        screen.set_clip(None)
        if self.max_scroll:
            draw_box(screen, self._scroll_thumb(), MUTED if self._drag_scrollbar else lerp_color(BORDER, MUTED, 0.4), 3)

        note = pygame.Rect(left, self.body.bottom + 7, right - left, 34)
        if self.message:
            draw_paragraph(screen, self.message, note, 13, lerp_color(CRITICAL, TEXT, 0.35))
        else:
            draw_text(screen, "The same seed and settings always recreate the same map.", (left, note.top + 12), 13, MUTED)
        for widget in self.footer_widgets:
            widget.draw(screen)
        if self.environment.is_open:
            self.environment.draw_list(screen, self.window)


def _paint_swatch(environment: Environment, size: tuple[int, int]) -> pygame.Surface:
    """Tiny landscape in the colours of an environment: grass, two trees and a stone."""
    palette, scale = PALETTES[environment], 4
    width, height = size[0] * scale, size[1] * scale
    canvas = blank(width, height, palette.grass_light)
    pygame.draw.rect(canvas, lerp_color(palette.grass_dark, palette.grass_light, 0.5), canvas.get_rect(),
                     border_radius=6 * scale)
    trees = list(palette.canopy.values())
    for x, y, (dark, middle, bright) in ((0.27, 0.52, trees[0]), (0.55, 0.42, trees[1])):
        centre, radius = pygame.Vector2(x * width, y * height), 0.30 * height
        for color, share, shift in ((dark, 1.0, 0.0), (middle, 0.80, 0.10), (bright, 0.42, 0.28)):
            pygame.draw.circle(canvas, color, centre - pygame.Vector2(shift, shift) * radius, radius * share)
    pygame.draw.circle(canvas, lerp_color(*palette.rocks, 0.5), (0.82 * width, 0.66 * height), 0.15 * height)
    return shrink(canvas, scale)
