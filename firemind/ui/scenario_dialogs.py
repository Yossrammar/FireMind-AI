"""The dialogs that save the present map under a name and load a saved one."""

from collections.abc import Callable
from pathlib import Path

import pygame

from firemind.config import BORDER, CRITICAL, MUTED, PANEL_HOVER, PRIMARY, SECONDARY, TEXT, WARNING
from firemind.ui.dialog import PAD, Dialog
from firemind.ui.theme import draw_box, draw_paragraph, draw_text
from firemind.ui.widgets import Button, TextField, Widget
from firemind.utils.drawing import lerp_color
from firemind.world.map_config import MAX_NAME_LENGTH
from firemind.world.scenario import SavedScenario, file_name


class SaveDialog(Dialog):
    size = 420, 206

    def __init__(self, on_save: Callable[[Path, str], str | None]):
        """`on_save` receives the file and the name. It returns an error message, or None if all went well."""
        super().__init__()
        self.title, self.error = "Save scenario", ""
        self.folder = Path()
        self._on_save = on_save
        self.name = TextField("Name of the scenario", MAX_NAME_LENGTH, on_change=self._edited)
        self.cancel = Button("", self.close, "Cancel")
        self.save = Button("", self.confirm, "Save", primary=True)
        self.widgets = (self.name, self.cancel, self.save)

    def _edited(self) -> None:
        self.error = ""

    @property
    def path(self) -> Path:
        return self.folder / file_name(self.name.text.strip())

    def open(self, name: str, folder: Path) -> None:
        self.folder, self.error, self.is_open = folder, "", True
        self.name.set_text(name)
        self.name.focused = True
        pygame.key.set_repeat(350, 35)  # holding Backspace deletes several characters

    def close(self) -> None:
        super().close()
        self.name.focused = False
        pygame.key.set_repeat()

    def confirm(self) -> None:
        name = self.name.text.strip()
        if name:
            self.error = self._on_save(self.path, name) or ""
            if not self.error:
                self.close()

    def place_widgets(self) -> None:
        self.name.rect = pygame.Rect(self.rect.left + PAD, self.rect.top + 58, self.rect.width - 2 * PAD, 34)
        self.save.rect = pygame.Rect(self.rect.right - PAD - 110, self.rect.bottom - 18 - 34, 110, 34)
        self.cancel.rect = pygame.Rect(self.save.rect.left - 8 - 84, self.save.rect.top, 84, 34)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.TEXTINPUT:
            self.name.type(event.text)
        elif event.type == pygame.KEYDOWN and event.key not in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
            self.name.press_key(event.key)
        else:
            super().handle(event)

    def update(self, dt: float, mouse) -> None:
        self.save.enabled = bool(self.name.text.strip())
        super().update(dt, mouse)

    def draw_content(self, screen: pygame.Surface) -> None:
        note, color = "Map, buildings, firebreaks and weather are saved. A running fire is not part of it.", MUTED
        if self.error:
            note, color = self.error, lerp_color(CRITICAL, TEXT, 0.35)
        elif self.name.text.strip() and self.path.exists():
            note, color = "A scenario with this name exists. Saving replaces it.", WARNING
        draw_paragraph(screen, note, pygame.Rect(self.rect.left + PAD, self.rect.top + 102, self.rect.width - 2 * PAD, 40),
                       13, color)


class _ScenarioList(Widget):
    """Scrolling list; a click selects an entry."""

    ROW, ROWS = 44, 6

    def __init__(self):
        super().__init__()
        self.entries: list[SavedScenario] = []
        self.selected = self.first = 0
        self.hovered = -1

    def show(self, entries: list[SavedScenario]) -> None:
        self.entries, self.selected, self.first = entries, 0, 0

    def scroll(self, rows: int) -> None:
        self.first = min(max(self.first + rows, 0), max(0, len(self.entries) - self.ROWS))

    def select(self, index: int) -> None:
        self.selected = min(max(index, 0), max(0, len(self.entries) - 1))
        self.first = min(max(self.first, self.selected - self.ROWS + 1), self.selected)

    def index_at(self, position) -> int:
        index = self.first + (position[1] - self.rect.top - 4) // self.ROW
        return index if self.rect.collidepoint(position) and self.first <= index < min(
            len(self.entries), self.first + self.ROWS) else -1

    def on_press(self, position) -> None:
        if self.index_at(position) >= 0:
            self.selected = self.index_at(position)

    def update(self, dt: float, mouse) -> None:
        super().update(dt, mouse)
        self.hovered = self.index_at(mouse)

    def draw(self, surface: pygame.Surface) -> None:
        draw_box(surface, self.rect, SECONDARY, 8, BORDER)
        if not self.entries:
            draw_text(surface, "No saved scenarios yet", self.rect.center, 14, MUTED, anchor="center")
        for line, entry in enumerate(self.entries[self.first:self.first + self.ROWS]):
            row = pygame.Rect(self.rect.left + 4, self.rect.top + 4 + line * self.ROW, self.rect.width - 16, self.ROW - 2)
            active = self.first + line == self.selected
            if active:
                draw_box(surface, row, lerp_color(SECONDARY, PRIMARY, 0.24), 6, PRIMARY)
            elif self.first + line == self.hovered:
                draw_box(surface, row, PANEL_HOVER, 6)
            draw_text(surface, entry.name, (row.left + 10, row.top + 13), 14, TEXT, "semibold", max_width=row.width - 20)
            draw_text(surface, entry.details, (row.left + 10, row.top + 30), 13, MUTED, max_width=row.width - 20)
        if len(self.entries) > self.ROWS:
            track = self.rect.height - 8
            top = self.rect.top + 4 + track * self.first // len(self.entries)
            draw_box(surface, (self.rect.right - 9, top, 5, track * self.ROWS // len(self.entries)), MUTED, 2)


class LoadDialog(Dialog):
    size = 420, 408

    def __init__(self, on_load: Callable[[Path], None]):
        super().__init__()
        self.title = "Load scenario"
        self._on_load = on_load
        self.list = _ScenarioList()
        self.cancel = Button("", self.close, "Cancel")
        self.load = Button("", self.confirm, "Load", primary=True)
        self.widgets = (self.list, self.cancel, self.load)

    def open(self, entries: list[SavedScenario]) -> None:
        self.list.show(entries)
        self.is_open = True

    def confirm(self) -> None:
        if self.list.entries:
            self.close()
            self._on_load(self.list.entries[self.list.selected].path)

    def place_widgets(self) -> None:
        self.list.rect = pygame.Rect(self.rect.left + PAD, self.rect.top + 58, self.rect.width - 2 * PAD,
                                     _ScenarioList.ROW * _ScenarioList.ROWS + 6)
        self.load.rect = pygame.Rect(self.rect.right - PAD - 110, self.rect.bottom - 18 - 34, 110, 34)
        self.cancel.rect = pygame.Rect(self.load.rect.left - 8 - 84, self.load.rect.top, 84, 34)

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEWHEEL:
            self.list.scroll(-event.y)
        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_UP, pygame.K_DOWN):
            self.list.select(self.list.selected + (1 if event.key == pygame.K_DOWN else -1))
        else:
            super().handle(event)

    def update(self, dt: float, mouse) -> None:
        self.load.enabled = bool(self.list.entries)
        super().update(dt, mouse)
