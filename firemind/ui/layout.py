"""Computes where the main areas go for any window size (no drawing)."""

from dataclasses import dataclass

import pygame

from firemind.config import MIN_WINDOW

TOP_HEIGHT = 58
STATUS_HEIGHT = 30
ONE_ROW_WIDTH = 1100          # from this width on the simulation bar needs only one row
SIMULATION_HEIGHTS = (48, 76)  # with one row and with two rows


@dataclass(frozen=True)
class Layout:
    top: pygame.Rect
    left: pygame.Rect
    viewport: pygame.Rect
    simulation: pygame.Rect  # control bar below the map
    right: pygame.Rect
    status: pygame.Rect


def compute_layout(width: int, height: int) -> Layout:
    """Side panels get a little wider on large screens; the viewport takes the rest."""
    width, height = max(width, MIN_WINDOW[0]), max(height, MIN_WINDOW[1])
    left_width = min(max(round(width * 0.145), 224), 264)
    right_width = min(max(round(width * 0.16), 248), 292)
    body = height - TOP_HEIGHT - STATUS_HEIGHT
    middle = width - left_width - right_width
    bar = SIMULATION_HEIGHTS[0 if middle >= ONE_ROW_WIDTH else 1]
    return Layout(
        top=pygame.Rect(0, 0, width, TOP_HEIGHT),
        left=pygame.Rect(0, TOP_HEIGHT, left_width, body),
        viewport=pygame.Rect(left_width, TOP_HEIGHT, middle, body - bar),
        simulation=pygame.Rect(left_width, TOP_HEIGHT + body - bar, middle, bar),
        right=pygame.Rect(width - right_width, TOP_HEIGHT, right_width, body),
        status=pygame.Rect(0, height - STATUS_HEIGHT, width, STATUS_HEIGHT),
    )
