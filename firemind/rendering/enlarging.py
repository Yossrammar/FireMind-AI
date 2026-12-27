"""Enlarging small images piece by piece, and copying only the parts that are not empty."""

import numpy as np
import pygame


def enlarge_rows(source: pygame.Surface, target: pygame.Surface, scale: float, first: int, last: int,
                 samples: int = 1) -> None:
    """Smoothly enlarge the cell rows first..last of `source` into the same rows of `target`.

    pygame spreads the FIRST to the LAST source pixel over the new size. Including one more
    sample at the end makes every cell exactly `scale` wide, so separately enlarged bands
    fit together without a visible seam.
    """
    top, bottom = round(first * scale), min(round(last * scale), target.get_height())
    if bottom <= top:
        return
    part = source.subsurface((0, first * samples, source.get_width(), (last - first) * samples + 1))
    place = target.subsurface((0, top, target.get_width(), bottom - top))
    pygame.transform.smoothscale(part, place.get_size(), place)


def used_parts(used: np.ndarray, scale: float, block: int = 4) -> list[pygame.Rect]:
    """Pixel rectangles covering all True cells of an enlarged image.

    Copying only these parts is faster than copying mostly empty images. The cells are
    checked in blocks of 4 x 4, and neighbouring blocks of a row are joined.
    """
    rows, cols = used.shape
    grown = np.pad(used, 1)  # one more cell on every side, because enlarging blurs across cell borders
    grown = grown | np.roll(grown, 1, 0) | np.roll(grown, -1, 0)
    grown = (grown | np.roll(grown, 1, 1) | np.roll(grown, -1, 1))[1:-1, 1:-1]
    parts = []
    for top in range(0, rows, block):
        filled = grown[top:top + block].any(axis=0)
        y0, y1 = round(top * scale), round(min(rows, top + block) * scale)
        start = None
        for left in range(0, cols + block, block):
            if left < cols and filled[left:left + block].any():
                start = left if start is None else start
            elif start is not None:
                x0, x1 = round(start * scale), round(min(cols, left) * scale)
                parts.append(pygame.Rect(x0, y0, x1 - x0, y1 - y0))
                start = None
    return parts
