"""A small dialog that asks before something is lost."""

from collections.abc import Callable

import pygame

from firemind.ui.dialog import PAD, Dialog
from firemind.ui.theme import draw_paragraph
from firemind.ui.widgets import Button


class ConfirmDialog(Dialog):
    def __init__(self):
        super().__init__()
        self.text = ""
        self._action: Callable[[], None] = lambda: None
        self.cancel = Button("", self.close, "Cancel")
        self.accept = Button("", self.confirm, primary=True)
        self.widgets = (self.cancel, self.accept)

    def open(self, title: str, text: str, label: str, action: Callable[[], None]) -> None:
        """`action` is carried out only if the user presses the button called `label`."""
        self.title, self.text, self.accept.label, self._action = title, text, label, action
        self.is_open = True

    def confirm(self) -> None:
        self.close()
        self._action()

    def place_widgets(self) -> None:
        self.accept.rect = pygame.Rect(self.rect.right - PAD - 136, self.rect.bottom - 18 - 34, 136, 34)
        self.cancel.rect = pygame.Rect(self.accept.rect.left - 8 - 84, self.accept.rect.top, 84, 34)

    def draw_content(self, screen: pygame.Surface) -> None:
        draw_paragraph(screen, self.text, pygame.Rect(self.rect.left + PAD, self.rect.top + 54,
                                                      self.rect.width - 2 * PAD, 50), 14)
