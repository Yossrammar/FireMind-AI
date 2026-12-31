"""Base of the small dialogs: a box in the middle of the darkened window that receives all input."""

import pygame

from firemind.config import BACKGROUND, BORDER, PANEL, TEXT
from firemind.ui.theme import draw_box, draw_text
from firemind.ui.widgets import Widget
from firemind.utils.drawing import blank, lerp_color

PAD = 24


class Dialog:
    size = 420, 168

    def __init__(self):
        self.is_open = False
        self.title = ""
        self.widgets: tuple[Widget, ...] = ()
        self.rect = pygame.Rect(0, 0, *self.size)

    def close(self) -> None:
        self.is_open = False
        for widget in self.widgets:
            widget.pressed = False

    def confirm(self) -> None:
        """What the Enter key does."""

    def resize(self, width: int, height: int) -> None:
        self.rect = pygame.Rect(0, 0, *self.size)
        self.rect.center = width // 2, height // 2
        self._veil = blank(width, height)
        self._veil.fill((*lerp_color(BACKGROUND, (0, 0, 0), 0.35), 175))
        self.place_widgets()

    def place_widgets(self) -> None:
        raise NotImplementedError

    def handle(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.close()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.confirm()
            return
        for widget in self.widgets:
            if widget.handle(event):
                return

    def update(self, dt: float, mouse) -> None:
        for widget in self.widgets:
            widget.update(dt, mouse if self.is_open else (-1, -1))

    def draw(self, screen: pygame.Surface) -> None:
        if not self.is_open:
            return
        screen.blit(self._veil, (0, 0))
        draw_box(screen, self.rect, PANEL, 12, BORDER)
        draw_text(screen, self.title, (self.rect.left + PAD, self.rect.top + 32), 18, TEXT, "semibold",
                  max_width=self.rect.width - 2 * PAD)
        self.draw_content(screen)
        for widget in self.widgets:
            widget.draw(screen)

    def draw_content(self, screen: pygame.Surface) -> None: ...
