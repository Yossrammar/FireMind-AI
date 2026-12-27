"""Fonts and basic shapes shared by the whole interface."""

import os
from functools import lru_cache
from pathlib import Path

import pygame

from firemind.config import MUTED, TEXT
from firemind.utils.drawing import blank, shrink

# Segoe UI ships with Windows; pygame's built-in font is the offline fallback.
FONT_FILES = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "bold": "segoeuib.ttf"}
FONT_FOLDER = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"


# Open fonts belong to pygame's font library, and pygame.quit() frees their memory.
# Using such a font later reads freed memory and crashes Python, so fonts must never
# outlive pygame. (Cached surfaces own their pixels and stay valid.)
_open_fonts: dict[tuple[int, str], pygame.font.Font] = {}


def font(size: int, weight: str = "regular") -> pygame.font.Font:
    key = (size, weight)
    if key not in _open_fonts:
        if not _open_fonts:
            # pygame calls this once, at the start of the next pygame.quit(), while the
            # font library is still open. The first font of a new session registers it again.
            pygame.register_quit(_open_fonts.clear)
        path = FONT_FOLDER / FONT_FILES[weight]
        _open_fonts[key] = pygame.font.Font(str(path) if path.exists() else None, size)
    return _open_fonts[key]


@lru_cache(maxsize=1024)
def _text_surface(text: str, size: int, color, weight: str) -> pygame.Surface:
    return font(size, weight).render(text, True, color)


def fit_text(text: str, max_width: int, size: int, weight: str = "regular") -> str:
    """Shorten the text with an ellipsis when it is wider than max_width."""
    if font(size, weight).size(text)[0] <= max_width:
        return text
    while text and font(size, weight).size(text + "…")[0] > max_width:
        text = text[:-1]
    return text.rstrip() + "…"


def draw_text(surface: pygame.Surface, text: str, position, size: int = 14, color=TEXT,
              weight: str = "regular", anchor: str = "midleft", max_width: int | None = None) -> pygame.Rect:
    """Draw one line; `anchor` is the rect attribute placed at `position`."""
    if max_width is not None:
        text = fit_text(text, max_width, size, weight)
    image = _text_surface(text, size, tuple(color), weight)
    return surface.blit(image, image.get_rect(**{anchor: (round(position[0]), round(position[1]))}))


def draw_paragraph(surface: pygame.Surface, text: str, rect: pygame.Rect, size: int = 13, color=MUTED) -> int:
    """Draw word-wrapped text and return the y coordinate below the last line."""
    line, y = "", rect.top
    height = font(size).get_linesize()
    for word in text.split() + [None]:
        candidate = f"{line} {word}".strip() if word else None
        if candidate and font(size).size(candidate)[0] <= rect.width:
            line = candidate
            continue
        draw_text(surface, line, (rect.left, y), size, color, anchor="topleft")
        y += height
        line = word
    return y


@lru_cache(maxsize=256)
def _disc(radius: int, color) -> pygame.Surface:
    canvas = blank(radius * 8, radius * 8, color)
    pygame.draw.circle(canvas, color, (radius * 4, radius * 4), radius * 4)
    return shrink(canvas, 4)


@lru_cache(maxsize=256)
def _rounded(width: int, height: int, radius: int, color) -> pygame.Surface:
    """Rounded rectangle whose corners are quarters of an anti-aliased disc."""
    surface = blank(width, height, color)
    radius = min(radius, width // 2, height // 2)
    surface.fill(color, (radius, 0, width - 2 * radius, height))
    surface.fill(color, (0, radius, width, height - 2 * radius))
    if radius:
        disc = _disc(radius, color)
        for x, sx in ((0, 0), (width - radius, radius)):
            for y, sy in ((0, 0), (height - radius, radius)):
                surface.fill((*color, 0), (x, y, radius, radius))
                surface.blit(disc, (x, y), (sx, sy, radius, radius))
    return surface


@lru_cache(maxsize=256)
def _bordered(width: int, height: int, radius: int, color, border) -> pygame.Surface:
    surface = _rounded(width, height, radius, border).copy()
    if width > 2 and height > 2:
        surface.blit(_rounded(width - 2, height - 2, radius - 1, color), (1, 1))
    return surface


def draw_box(surface: pygame.Surface, rect, color, radius: int = 8, border=None) -> None:
    """Filled rounded rectangle with an optional one-pixel border."""
    rect = pygame.Rect(rect)
    if rect.width <= 0 or rect.height <= 0:
        return
    if border:
        surface.blit(_bordered(rect.width, rect.height, radius, tuple(color), tuple(border)), rect)
    else:
        surface.blit(_rounded(rect.width, rect.height, radius, tuple(color)), rect)
