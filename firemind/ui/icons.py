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


def _pencil(c, color, u):
    """Pencil pointing to the lower left, above a short line."""
    pygame.draw.polygon(c, color, _points(u, (0.12, 0.80), (0.18, 0.58), (0.34, 0.74)))
    pygame.draw.polygon(c, color, _points(u, (0.23, 0.53), (0.59, 0.17), (0.75, 0.33), (0.39, 0.69)))
    pygame.draw.polygon(c, color, _points(u, (0.64, 0.12), (0.70, 0.06), (0.86, 0.22), (0.80, 0.28)))
    thick_line(c, color, *_points(u, (0.52, 0.86), (0.86, 0.86)), 0.09 * u)


def _eraser(c, color, u):
    """Tilted eraser: a solid and a hollow half."""
    pygame.draw.polygon(c, color, _points(u, (0.40, 0.33), (0.62, 0.11), (0.90, 0.39), (0.68, 0.61)))
    outline = _points(u, (0.40, 0.33), (0.14, 0.59), (0.33, 0.78), (0.51, 0.78), (0.68, 0.61))
    for a, b in zip(outline, outline[1:]):
        thick_line(c, color, a, b, 0.07 * u)
    thick_line(c, color, *_points(u, (0.30, 0.88), (0.86, 0.88)), 0.07 * u)


def _play(c, color, u):
    pygame.draw.polygon(c, color, _points(u, (0.27, 0.14), (0.86, 0.50), (0.27, 0.86)))


def _pause(c, color, u):
    for x in (0.23, 0.57):
        pygame.draw.rect(c, color, (x * u, 0.16 * u, 0.20 * u, 0.68 * u), border_radius=int(0.05 * u))


def _step(c, color, u):
    """Play symbol that stops at a bar."""
    pygame.draw.polygon(c, color, _points(u, (0.18, 0.17), (0.66, 0.50), (0.18, 0.83)))
    pygame.draw.rect(c, color, (0.69 * u, 0.17 * u, 0.14 * u, 0.66 * u), border_radius=int(0.04 * u))


def _reset_fire(c, color, u):
    """Circular arrow around a flame."""
    arc = [(0.5 + 0.40 * math.cos(math.radians(a)), 0.52 + 0.40 * math.sin(math.radians(a)))
           for a in range(-60, 216, 10)]
    points = _points(u, *arc)
    for a, b in zip(points, points[1:]):
        thick_line(c, color, a, b, 0.085 * u)
    pygame.draw.polygon(c, color, _points(u, (0.02, 0.34), (0.34, 0.30), (0.14, 0.03)))
    flame = (_curve((0.54, 0.26), (0.58, 0.40), (0.70, 0.46), (0.70, 0.59))
             + _curve((0.70, 0.59), (0.70, 0.80), (0.30, 0.80), (0.30, 0.59))
             + _curve((0.30, 0.59), (0.30, 0.46), (0.50, 0.44), (0.54, 0.26)))
    pygame.draw.polygon(c, color, _points(u, *flame))


def _inspect(c, color, u):
    """Magnifying glass."""
    pygame.draw.circle(c, color, (0.42 * u, 0.42 * u), 0.31 * u, int(0.095 * u))
    thick_line(c, color, *_points(u, (0.65, 0.65), (0.87, 0.87)), 0.13 * u)


def _flame(c, color, u):
    """Flame with a hollow core."""
    outer = (_curve((0.54, 0.05), (0.58, 0.26), (0.84, 0.36), (0.84, 0.62))
             + _curve((0.84, 0.62), (0.84, 0.84), (0.69, 0.95), (0.50, 0.95))
             + _curve((0.50, 0.95), (0.30, 0.95), (0.16, 0.82), (0.16, 0.61))
             + _curve((0.16, 0.61), (0.16, 0.47), (0.24, 0.39), (0.28, 0.27))
             + _curve((0.28, 0.27), (0.32, 0.36), (0.35, 0.39), (0.39, 0.41))
             + _curve((0.39, 0.41), (0.49, 0.31), (0.55, 0.20), (0.54, 0.05)))
    inner = (_curve((0.52, 0.50), (0.56, 0.60), (0.66, 0.64), (0.66, 0.74))
             + _curve((0.66, 0.74), (0.66, 0.89), (0.34, 0.89), (0.34, 0.74))
             + _curve((0.34, 0.74), (0.34, 0.66), (0.48, 0.62), (0.52, 0.50)))
    pygame.draw.polygon(c, color, _points(u, *outer))
    pygame.draw.polygon(c, (*color[:3], 0), _points(u, *inner))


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


def _shovel(c, color, u):
    """Spade standing in the ground."""
    thick_line(c, color, *_points(u, (0.36, 0.12), (0.64, 0.12)), 0.09 * u)
    thick_line(c, color, *_points(u, (0.50, 0.12), (0.50, 0.55)), 0.09 * u)
    pygame.draw.polygon(c, color, _points(u, (0.30, 0.46), (0.70, 0.46), (0.68, 0.72), (0.50, 0.92), (0.32, 0.72)))


def _sprout(c, color, u):
    """Young plant with two leaves."""
    thick_line(c, color, *_points(u, (0.50, 0.42), (0.50, 0.88)), 0.09 * u)
    pygame.draw.polygon(c, color, _points(u, (0.50, 0.56), (0.24, 0.52), (0.10, 0.24), (0.36, 0.28)))
    pygame.draw.polygon(c, color, _points(u, (0.50, 0.44), (0.76, 0.40), (0.90, 0.12), (0.64, 0.16)))
    thick_line(c, color, *_points(u, (0.26, 0.90), (0.74, 0.90)), 0.08 * u)


def _tray(c, color, u):
    for a, b in (((0.14, 0.60), (0.14, 0.86)), ((0.14, 0.86), (0.86, 0.86)), ((0.86, 0.86), (0.86, 0.60))):
        thick_line(c, color, *_points(u, a, b), 0.09 * u)


def _save(c, color, u):
    """Arrow into a tray."""
    _tray(c, color, u)
    thick_line(c, color, *_points(u, (0.50, 0.10), (0.50, 0.44)), 0.10 * u)
    pygame.draw.polygon(c, color, _points(u, (0.27, 0.40), (0.73, 0.40), (0.50, 0.68)))


def _load(c, color, u):
    """Open folder."""
    pygame.draw.polygon(c, color, _points(u, (0.08, 0.20), (0.38, 0.20), (0.47, 0.31), (0.84, 0.31), (0.84, 0.42),
                                          (0.26, 0.42), (0.08, 0.76)))
    pygame.draw.polygon(c, color, _points(u, (0.31, 0.50), (0.96, 0.50), (0.80, 0.84), (0.13, 0.84)))


def _undo(c, color, u, mirrored=False):
    """Arrow that turns back."""
    points = [(0.20, 0.36), (0.62, 0.36)] + [(0.62 + 0.22 * math.sin(math.radians(a)), 0.58 - 0.22 * math.cos(math.radians(a)))
                                             for a in range(0, 181, 15)] + [(0.34, 0.80)]
    tip = [(0.06, 0.36), (0.32, 0.14), (0.32, 0.58)]
    points, tip = ([(1 - x if mirrored else x, y) for x, y in part] for part in (points, tip))
    for a, b in zip(points, points[1:]):
        thick_line(c, color, *_points(u, a, b), 0.095 * u)
    pygame.draw.polygon(c, color, _points(u, *tip))


def _redo(c, color, u):
    _undo(c, color, u, mirrored=True)


PAINTERS = {"plus": _plus, "minus": _minus, "reset": _reset, "new_map": _new_map, "fullscreen": _fullscreen,
            "windowed": _windowed, "fit": _fit, "target": _target, "grid": _grid, "cursor": _cursor, "dice": _dice,
            "pencil": _pencil, "eraser": _eraser, "inspect": _inspect, "flame": _flame, "play": _play, "pause": _pause, "step": _step, "reset_fire": _reset_fire, "copy": _copy, "check": _check, "chevron": _chevron,
            "logo": _logo, "shovel": _shovel, "sprout": _sprout, "save": _save, "load": _load, "undo": _undo, "redo": _redo}


@lru_cache(maxsize=256)
def icon(name: str, size: int, color=(255, 255, 255)) -> pygame.Surface:
    canvas = blank(size * SS, size * SS, color)
    PAINTERS[name](canvas, color, size * SS)
    return shrink(canvas, SS)
