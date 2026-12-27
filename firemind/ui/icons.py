"""Original vector icons. Each painter draws on a unit square scaled by `u`."""

import math
from functools import lru_cache

import pygame

from firemind.config import BACKGROUND, FIRE, PRIMARY, WARNING
from firemind.utils.drawing import blank, shrink, thick_line

SS = 6


def _points(u: float, *points):
    return [(x * u, y * u) for x, y in points]


def _plus(c, color, u):
    thick_line(c, color, (0.22 * u, 0.5 * u), (0.78 * u, 0.5 * u), 0.10 * u)
    thick_line(c, color, (0.5 * u, 0.22 * u), (0.5 * u, 0.78 * u), 0.10 * u)


def _minus(c, color, u):
    thick_line(c, color, (0.22 * u, 0.5 * u), (0.78 * u, 0.5 * u), 0.10 * u)


def _reset(c, color, u):
    """Circular arrow."""
    arc = [(0.5 + 0.31 * math.cos(math.radians(a)), 0.53 + 0.31 * math.sin(math.radians(a)))
           for a in range(-50, 241, 10)]
    points = _points(u, *arc)
    for a, b in zip(points, points[1:]):
        thick_line(c, color, a, b, 0.095 * u)
    pygame.draw.polygon(c, color, _points(u, (0.16, 0.12), (0.50, 0.24), (0.22, 0.46)))


def _new_map(c, color, u):
    """Folded map with a small plus."""
    outline = _points(u, (0.12, 0.26), (0.37, 0.16), (0.62, 0.26), (0.87, 0.16), (0.87, 0.52))
    for a, b in zip(outline, outline[1:]):
        thick_line(c, color, a, b, 0.075 * u)
    for a, b in (((0.12, 0.26), (0.12, 0.82)), ((0.12, 0.82), (0.37, 0.72)), ((0.37, 0.72), (0.52, 0.78)),
                 ((0.37, 0.16), (0.37, 0.72)), ((0.62, 0.26), (0.62, 0.52))):
        thick_line(c, color, *_points(u, a, b), 0.075 * u)
    thick_line(c, color, *_points(u, (0.62, 0.76), (0.90, 0.76)), 0.085 * u)
    thick_line(c, color, *_points(u, (0.76, 0.62), (0.76, 0.90)), 0.085 * u)


def _corners(c, color, u, inner: float, outer: float):
    """Four L-shaped corners; the bend is at `outer` and the arms end at `inner`."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            bend = (0.5 + sx * outer, 0.5 + sy * outer)
            thick_line(c, color, *_points(u, bend, (0.5 + sx * inner, 0.5 + sy * outer)), 0.09 * u)
            thick_line(c, color, *_points(u, bend, (0.5 + sx * outer, 0.5 + sy * inner)), 0.09 * u)


def _fullscreen(c, color, u):
    _corners(c, color, u, 0.14, 0.34)


def _windowed(c, color, u):
    _corners(c, color, u, 0.36, 0.13)


def _fit(c, color, u):
    _corners(c, color, u, 0.20, 0.36)
    pygame.draw.rect(c, color, (0.34 * u, 0.38 * u, 0.32 * u, 0.24 * u), border_radius=int(0.05 * u))


def _target(c, color, u):
    pygame.draw.circle(c, color, (0.5 * u, 0.5 * u), 0.27 * u, int(0.085 * u))
    pygame.draw.circle(c, color, (0.5 * u, 0.5 * u), 0.08 * u)
    for a, b in (((0.5, 0.10), (0.5, 0.24)), ((0.5, 0.76), (0.5, 0.90)),
                 ((0.10, 0.5), (0.24, 0.5)), ((0.76, 0.5), (0.90, 0.5))):
        thick_line(c, color, *_points(u, a, b), 0.085 * u)


def _grid(c, color, u):
    for v in (0.18, 0.393, 0.607, 0.82):
        thick_line(c, color, *_points(u, (0.18, v), (0.82, v)), 0.065 * u)
        thick_line(c, color, *_points(u, (v, 0.18), (v, 0.82)), 0.065 * u)


def _cursor(c, color, u):
    pygame.draw.polygon(c, color, _points(u, (0.26, 0.12), (0.26, 0.78), (0.42, 0.63), (0.54, 0.88),
                                          (0.65, 0.83), (0.54, 0.58), (0.76, 0.56)))


def _dice(c, color, u):
    pygame.draw.rect(c, color, (0.13 * u, 0.13 * u, 0.74 * u, 0.74 * u), int(0.085 * u), int(0.17 * u))
    for x, y in ((0.33, 0.33), (0.67, 0.33), (0.5, 0.5), (0.33, 0.67), (0.67, 0.67)):
        pygame.draw.circle(c, color, (x * u, y * u), 0.072 * u)


def _copy(c, color, u):
    """Two overlapping sheets."""
    for a, b in (((0.16, 0.62), (0.16, 0.16)), ((0.16, 0.16), (0.60, 0.16))):
        thick_line(c, color, *_points(u, a, b), 0.08 * u)
    pygame.draw.rect(c, color, (0.32 * u, 0.32 * u, 0.54 * u, 0.54 * u), int(0.085 * u), int(0.10 * u))


def _check(c, color, u):
    thick_line(c, color, *_points(u, (0.18, 0.54), (0.40, 0.76)), 0.11 * u)
    thick_line(c, color, *_points(u, (0.40, 0.76), (0.82, 0.28)), 0.11 * u)


def _chevron(c, color, u):
    thick_line(c, color, *_points(u, (0.26, 0.40), (0.5, 0.64)), 0.095 * u)
    thick_line(c, color, *_points(u, (0.5, 0.64), (0.74, 0.40)), 0.095 * u)


def _curve(p0, p1, p2, p3, steps=16):
    """Sample a cubic Bezier curve."""
    return [tuple((1 - t) ** 3 * p0[i] + 3 * (1 - t) ** 2 * t * p1[i] + 3 * (1 - t) * t * t * p2[i] + t**3 * p3[i]
                  for i in range(2)) for t in (n / steps for n in range(steps + 1))]


def _logo(c, _color, u):
    """A flame whose core is a small neural network: fire plus reasoning."""
    flame = (_curve((0.54, 0.03), (0.60, 0.22), (0.86, 0.36), (0.86, 0.62))
             + _curve((0.86, 0.62), (0.86, 0.84), (0.70, 0.97), (0.50, 0.97))
             + _curve((0.50, 0.97), (0.28, 0.97), (0.13, 0.82), (0.13, 0.60))
             + _curve((0.13, 0.60), (0.13, 0.46), (0.22, 0.38), (0.27, 0.26))
             + _curve((0.27, 0.26), (0.32, 0.34), (0.34, 0.38), (0.38, 0.40))
             + _curve((0.38, 0.40), (0.48, 0.30), (0.55, 0.18), (0.54, 0.03)))
    pygame.draw.polygon(c, FIRE, _points(u, *flame))
    glow = [(0.5 + (x - 0.5) * 0.74, 0.97 + (y - 0.97) * 0.72 - 0.045) for x, y in flame]
    pygame.draw.polygon(c, WARNING, _points(u, *glow))
    nodes = _points(u, (0.50, 0.50), (0.33, 0.72), (0.67, 0.72))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        thick_line(c, BACKGROUND, nodes[a], nodes[b], 0.055 * u)
    for node in nodes:
        pygame.draw.circle(c, BACKGROUND, node, 0.105 * u)
        pygame.draw.circle(c, PRIMARY, node, 0.058 * u)


PAINTERS = {"plus": _plus, "minus": _minus, "reset": _reset, "new_map": _new_map, "fullscreen": _fullscreen,
            "windowed": _windowed, "fit": _fit, "target": _target, "grid": _grid, "cursor": _cursor, "dice": _dice,
            "copy": _copy, "check": _check, "chevron": _chevron,
            "logo": _logo}


@lru_cache(maxsize=256)
def icon(name: str, size: int, color=(255, 255, 255)) -> pygame.Surface:
    canvas = blank(size * SS, size * SS, color)
    PAINTERS[name](canvas, color, size * SS)
    return shrink(canvas, SS)
