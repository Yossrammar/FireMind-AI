"""Drawing helpers built on supersampling: paint large, shrink smoothly, get clean edges."""

import pygame


def lerp_color(a, b, t: float) -> tuple[int, int, int]:
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def shade(color, factor: float) -> tuple[int, int, int]:
    """Darken (factor < 1) or brighten (factor > 1) a colour."""
    return tuple(max(0, min(255, round(c * factor))) for c in color[:3])


def blank(width: int, height: int, fringe=(0, 0, 0)) -> pygame.Surface:
    """Transparent surface. `fringe` is the colour that blends into anti-aliased edges."""
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    surface.fill((*fringe, 0))
    return surface


def shrink(surface: pygame.Surface, factor: int) -> pygame.Surface:
    width, height = surface.get_size()
    return pygame.transform.smoothscale(surface, (max(1, width // factor), max(1, height // factor)))


def blur(surface: pygame.Surface, strength: int) -> pygame.Surface:
    """Cheap soft blur: shrink, then enlarge again."""
    return pygame.transform.smoothscale(shrink(surface, strength), surface.get_size())


def thick_line(surface: pygame.Surface, color, start, end, width: float) -> None:
    """Line with round ends (pygame's own thick lines have crooked ends)."""
    a, b = pygame.Vector2(start), pygame.Vector2(end)
    if a != b:
        side = (b - a).normalize().rotate(90) * (width / 2)
        pygame.draw.polygon(surface, color, (a + side, b + side, b - side, a - side))
    pygame.draw.circle(surface, color, a, width / 2)
    pygame.draw.circle(surface, color, b, width / 2)
