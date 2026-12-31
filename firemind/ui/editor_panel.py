"""The toolbox that takes the place of the right sidebar while the map is edited."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from firemind.config import BORDER, MUTED, PANEL, PANEL_HOVER, PRIMARY, SECONDARY, TEXT
from firemind.editor import BRUSH_SIZES, EDITOR_TOOLS, HOUSE_SIZES, HOUSE_TOOL, EditorTool
from firemind.rendering.editor_art import editor_art
from firemind.ui.icons import icon
from firemind.ui.theme import draw_box, draw_paragraph, draw_text
from firemind.ui.widgets import Button, Segmented, Widget
from firemind.utils.drawing import lerp_color

if TYPE_CHECKING:
    from firemind.app import App

GAP, PAD = 10, 14    # as in the other sidebars
COLUMNS, SPACE = 2, 8
CARD_HEIGHTS = 72, 96  # the cards use the available height between these limits
CAPTION = 24
BRUSH_HEIGHT = 46
DETAILS_HEIGHT = 118


class TerrainCard(Widget):
    """Picture and name of one tool. Exactly one card is active."""

    def __init__(self, tool: EditorTool, app: App):
        super().__init__(tool.label)
        self.tool, self.app = tool, app
        self._picture: pygame.Surface | None = None
        self._picture_key = None

    def on_click(self) -> None:
        self.app.select_editor_tool(self.tool)

    def is_active(self) -> bool:
        return self.app.editor is not None and self.app.editor.tool is self.tool

    def _current_picture(self) -> pygame.Surface:
        """In the colours of the map; painted again only when the map or the size has changed."""
        environment = self.app.state.world.config.environment
        size = self.rect.width - 8, self.rect.height - CAPTION - 4
        if self._picture_key != (environment, size):
            self._picture_key = environment, size
            if self.tool.terrain is None:
                self._picture = icon("eraser", 34, MUTED)
            else:
                self._picture = editor_art(environment).picture(self.tool.terrain, size)
        return self._picture

    def draw(self, surface: pygame.Surface) -> None:
        active, tint = self.is_active(), self._tint
        fill = lerp_color(SECONDARY, PRIMARY, 0.24) if active else lerp_color(SECONDARY, PANEL_HOVER, tint)
        draw_box(surface, self.rect, fill, 7, PRIMARY if active else lerp_color(BORDER, PRIMARY, tint * 0.6))
        picture = self._current_picture()
        middle = self.rect.top + 4 + (self.rect.height - CAPTION - 4) // 2
        surface.blit(picture, picture.get_rect(center=(self.rect.centerx, middle)))
        draw_text(surface, self.tool.label, (self.rect.centerx, self.rect.bottom - CAPTION // 2 - 1), 13,
                  TEXT if active or tint else MUTED, "semibold" if active else "regular", "center",
                  max_width=self.rect.width - 6)


class EditorPanel:
    def __init__(self, app: App):
        self.app = app
        self.cards = [TerrainCard(tool, app) for tool in EDITOR_TOOLS]
        self.brush = Segmented([(size, str(size)) for size in BRUSH_SIZES], lambda: app.editor and app.editor.brush_size,
                               app.set_brush_size, "Diameter in cells  ([ and ])")
        self.house = Segmented([(size, f"{size[0]}×{size[1]}") for size in HOUSE_SIZES],
                               lambda: app.editor and app.editor.house_size, app.set_house_size, "Columns × rows  ([ and ])")
        self.undo = Button("undo", app.undo_edit, tooltip="Undo the last step  (Ctrl+Z)")
        self.redo = Button("redo", app.redo_edit, tooltip="Redo  (Ctrl+Y)")
        self.apply = Button("", app.apply_edits, "Apply Changes", "Take over the changes and leave the editor", primary=True)
        self.cancel = Button("", app.cancel_editing, "Cancel", "Leave the editor and keep the map  (Esc)")

    @property
    def uses_houses(self) -> bool:
        return self.app.editor is not None and self.app.editor.tool is HOUSE_TOOL

    @property
    def widgets(self) -> list[Widget]:
        """The size of the brush or, for the building tool, that of the house."""
        return [*self.cards, self.house if self.uses_houses else self.brush, self.undo, self.redo, self.apply, self.cancel]

    def update(self) -> None:
        editor = self.app.editor
        self.undo.enabled, self.redo.enabled = editor is not None and editor.can_undo, editor is not None and editor.can_redo

    def resize(self, area: pygame.Rect) -> None:
        x, inner = area.left + GAP, area.width - 2 * GAP
        lines = -(-len(self.cards) // COLUMNS)
        fixed = 5 * GAP + 38 + (lines - 1) * SPACE + PAD + BRUSH_HEIGHT + DETAILS_HEIGHT + 34
        height = min(max((area.height - fixed) // lines, CARD_HEIGHTS[0]), CARD_HEIGHTS[1])
        self.palette_box = pygame.Rect(x, area.top + GAP, inner, 38 + lines * height + (lines - 1) * SPACE + PAD)
        width = (inner - 2 * PAD - (COLUMNS - 1) * SPACE) // COLUMNS
        for i, card in enumerate(self.cards):
            card.rect = pygame.Rect(x + PAD + (width + SPACE) * (i % COLUMNS),
                                    self.palette_box.top + 38 + (height + SPACE) * (i // COLUMNS), width, height)
        self.brush_box = pygame.Rect(x, self.palette_box.bottom + GAP, inner, BRUSH_HEIGHT)
        self.brush.rect = pygame.Rect(self.brush_box.right - PAD - 128, self.brush_box.top + 8, 128, 30)
        self.house.rect = pygame.Rect(self.brush_box.right - PAD - 144, self.brush_box.top + 8, 144, 30)
        self.details_box = pygame.Rect(x, self.brush_box.bottom + GAP, inner, DETAILS_HEIGHT)
        self.redo.rect = pygame.Rect(self.details_box.right - PAD - 30, self.details_box.bottom - 34, 30, 26)
        self.undo.rect = self.redo.rect.move(-36, 0)
        y = self.details_box.bottom + GAP
        self.apply.rect = pygame.Rect(x, y, inner - 8 - 80, 34)
        self.cancel.rect = pygame.Rect(self.apply.rect.right + 8, y, 80, 34)

    def draw(self, screen: pygame.Surface) -> None:
        """The boxes and texts. The interface draws the cards and buttons with its other widgets."""
        editor = self.app.editor
        for box, title, line in ((self.palette_box, "Terrain palette", 20), (self.brush_box, "House" if self.uses_houses else "Brush size", BRUSH_HEIGHT // 2 - 1),
                                 (self.details_box, editor.tool.label, 20)):
            draw_box(screen, box, PANEL, 10, BORDER)
            draw_text(screen, title, (box.left + PAD, box.top + line), 13, TEXT, "semibold")
        box = self.details_box
        draw_paragraph(screen, editor.tool.description, pygame.Rect(box.left + PAD, box.top + 35, box.width - 2 * PAD, 54))
        count = editor.changed_count
        note = f"{count:,} cell{'s' if count != 1 else ''} changed" if count else "No changes yet"
        draw_text(screen, note, (box.left + PAD, box.bottom - 21), 13, TEXT if count else MUTED,
                  max_width=self.undo.rect.left - box.left - PAD - 4)
