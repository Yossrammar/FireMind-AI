"""Scaling parts of an image so that they fit exactly into a complete, already scaled image."""

import numpy as np
import pygame


def _aligned_span(first: float, last: float, source_size: int, target_size: int) -> tuple[int, int, int, int]:
    """Choose pixels (source start, source end, target start, target end) that cover first..last of the target.

    A part scaled on its own only matches the complete scaled image if it starts and ends at places
    where both have a pixel border. The best places up to 24 pixels further out are used.
    """
    enlarging = int(target_size > source_size)  # pygame maps the first to the last pixel when enlarging
    ratio = (source_size - enlarging) / target_size

    def best(places) -> int:
        return min((p for p in places if 0 <= p <= target_size), key=lambda p: round(abs(p * ratio - round(p * ratio)), 4))

    start = best(range(max(0, int(first)), max(0, int(first)) - 25, -1))
    end = best(range(min(target_size, int(last)), min(target_size, int(last)) + 25))
    return round(start * ratio), round(end * ratio) + enlarging, start, end


def rescale_part(source: pygame.Surface, target: pygame.Surface, part: pygame.Rect) -> None:
    """Renew one part (in source pixels) of `target`, which is a smoothly scaled copy of `source`."""
    part = part.clip(source.get_rect())
    if not part:
        return
    spans = []
    for first, last, source_size, target_size in zip(part.topleft, part.bottomright, source.get_size(), target.get_size()):
        ratio = (source_size - int(target_size > source_size)) / target_size
        spans.append(_aligned_span(int(first / ratio) - 2, int(last / ratio) + 3, source_size, target_size))
    (left, right, x0, x1), (top, bottom, y0, y1) = spans
    place = target.subsurface((x0, y0, x1 - x0, y1 - y0))
    pygame.transform.smoothscale(source.subsurface((left, top, right - left, bottom - top)), place.get_size(), place)


def enlarge_part(source: pygame.Surface, origin: tuple[int, int], source_size: tuple[int, int],
                 target_size: tuple[int, int], wanted: pygame.Rect) -> pygame.Surface:
    """Cut the rectangle `wanted` out of an image enlarged to `target_size`, without having all of it.

    `source` is the available part of the small image (complete size: `source_size`) and begins at `origin`.
    Every new pixel mixes the 2 x 2 nearest old ones, with the same positions as in pygame's smoothscale.
    The result fits therefore exactly into an image that was enlarged as a whole.
    """
    if wanted.size == target_size:
        return pygame.transform.smoothscale(source, target_size)
    weights = []  # one matrix per direction: new pixels x old pixels
    for axis, first in enumerate(wanted.topleft):
        position = np.arange(first, first + wanted.size[axis]) * (source_size[axis] - 1) / target_size[axis]
        index = position.astype(int)
        share = position - index
        matrix, rows = np.zeros((len(position), source.get_size()[axis]), dtype=np.float32), np.arange(len(position))
        matrix[rows, index - origin[axis]] = 1 - share
        matrix[rows, index - origin[axis] + 1] = share
        weights.append(matrix)
    colors = pygame.surfarray.array3d(source).astype(np.float32)
    for matrix in weights:  # enlarge the first axis, then swap the axes; after two rounds they are in order again
        length, others = colors.shape[0], colors.shape[1]
        colors = (matrix @ colors.reshape(length, -1)).reshape(-1, others, 3).transpose(1, 0, 2)
    result = pygame.Surface(wanted.size, 0, source)
    pygame.surfarray.blit_array(result, (colors + 0.01).astype(np.uint8))  # 0.01: rounding errors
    return result
