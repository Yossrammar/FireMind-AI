"""Animated water: soft ripples that drift with the current of a river or slowly over painted water.

Only a few hundred short lines are drawn per frame, on top of the cached terrain.
"""

import math

import numpy as np
import pygame

from firemind.camera import Camera
from firemind.world.world_map import WorldMap

RIPPLES_PER_CELL = 5.0
MAX_RIPPLES = 320  # approximate limit per frame for all rivers together
MAX_PAINTED_RIPPLES = 160  # the same for painted water
HIGHLIGHT = (222, 242, 240)
POINTS = np.linspace(-0.5, 0.5, 9)  # sample positions along one ripple


class WaterAnimation:
    """Ripples of one river (`index` selects it)."""

    def __init__(self, world: WorldMap, index: int):
        river = world.rivers[index]
        rng = np.random.default_rng((world.seed, 2, index))
        self.budget = MAX_RIPPLES / len(world.rivers)
        self.cols, self.rows = world.cols, world.rows
        points = river.points
        steps = np.hypot(*np.diff(points, axis=0).T)
        self.distance = np.concatenate(((0.0,), np.cumsum(steps)))  # arc length at each point
        self.length = float(self.distance[-1])
        self.points = points
        self.half_width = river.half_width
        tangent = np.gradient(points, self.distance, axis=0)
        self.normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))

        count = int(self.length * RIPPLES_PER_CELL)
        self.start = rng.uniform(0, self.length, count)
        self.lateral = rng.uniform(-0.74, 0.74, count)  # 0 = middle of the river, 1 = bank
        self.size = rng.uniform(0.25, 0.8, count)
        self.speed = 0.55 * (1 - 0.6 * self.lateral**2) * rng.uniform(0.8, 1.2, count)
        self.phase = rng.uniform(0, 1, count)
        self.period = rng.uniform(2.5, 5.0, count)
        self.wave = rng.uniform(0.02, 0.06, count)

        # Centre, half length and direction of every bridge deck.
        self.decks = []
        for (ax, ay), (bx, by) in world.bridges:
            length = max(np.hypot(bx - ax, by - ay), 1e-6)
            self.decks.append(((ax + bx) / 2, (ay + by) / 2, length / 2, (bx - ax) / length, (by - ay) / length))

    def draw(self, screen: pygame.Surface, camera: Camera, time: float, filled: np.ndarray | None = None) -> None:
        # When zoomed out, a longer part of the river is visible: use fewer ripples per cell.
        visible_cells = max(camera.viewport[2:]) / camera.scale
        n = int(len(self.start) * min(1.0, self.budget / (RIPPLES_PER_CELL * visible_cells)))

        # Each ripple lives for `period` seconds: it fades in, drifts and fades out.
        age = (time / self.period[:n] + self.phase[:n]) % 1.0
        s = (self.start[:n] + self.speed[:n] * self.period[:n] * age) % self.length
        strength = np.sin(np.pi * age) ** 2 * 0.55

        # Follow the curve of the river: position = river centre + lateral offset.
        along = s[:, None] + POINTS * self.size[:n, None]
        lateral = self.lateral[:n, None] * np.interp(along, self.distance, self.half_width)
        lateral = lateral + self.wave[:n, None] * np.sin(POINTS * 7 + self.phase[:n, None] * 6)
        x = np.interp(along, self.distance, self.points[:, 0]) + lateral * np.interp(along, self.distance, self.normal[:, 0])
        y = np.interp(along, self.distance, self.points[:, 1]) + lateral * np.interp(along, self.distance, self.normal[:, 1])

        # Hide ripples that would be painted over a bridge or outside the map.
        visible = strength > 0.03
        for cx, cy, half_length, ux, uy in self.decks:
            beside = np.abs((y - cy) * ux - (x - cx) * uy)
            lengthwise = np.abs((x - cx) * ux + (y - cy) * uy)
            visible &= ~((beside < 1.05) & (lengthwise < half_length)).any(axis=1)
        visible &= (x.min(axis=1) > 0.05) & (x.max(axis=1) < self.cols - 0.05)
        visible &= (y.min(axis=1) > 0.05) & (y.max(axis=1) < self.rows - 0.05)
        if filled is not None:  # parts of the river that were filled up in the editor
            visible &= ~filled[np.clip(y.astype(int), 0, self.rows - 1), np.clip(x.astype(int), 0, self.cols - 1)].any(axis=1)
        _draw_ripples(screen, camera, x, y, strength, visible)


class PaintedWaterAnimation:
    """Ripples on water that was painted in the editor. Their places depend only on the seed and the cell."""

    PER_CELL = 4

    def __init__(self, world: WorldMap):
        shape = *world.terrain.shape, self.PER_CELL
        rng = np.random.default_rng((world.seed, 12))
        self._x = rng.uniform(0, 1, shape) + np.arange(world.cols)[None, :, None]
        self._y = rng.uniform(0, 1, shape) + np.arange(world.rows)[:, None, None]
        self._size, self._phase = rng.uniform(0.22, 0.55, shape), rng.uniform(0, 1, shape)
        self._period = rng.uniform(2.5, 5.0, shape)
        self.set_water(np.zeros(world.terrain.shape, dtype=bool), None)

    def set_water(self, cells: np.ndarray, distance) -> None:
        """`cells` marks the painted water, `distance(x, y)` tells how far away the shore is."""
        self._data = [values[cells].ravel() for values in (self._x, self._y, self._size, self._phase, self._period)]
        if cells.any():  # only where a whole ripple has room
            x, y, size = self._data[:3]
            room = np.minimum.reduce([distance(x + side * size, y) for side in (-0.5, 0, 0.7)]) > 0.16
            self._data = [values[room] for values in self._data]

    def draw(self, screen: pygame.Surface, camera: Camera, time: float) -> None:
        x, y, size, phase, period = self._data
        left, top = camera.screen_to_world(*camera.viewport[:2])
        right, bottom = left + camera.viewport[2] / camera.scale, top + camera.viewport[3] / camera.scale
        seen = np.flatnonzero((x > left) & (x < right) & (y > top) & (y < bottom))
        seen = seen[::max(1, math.ceil(len(seen) / MAX_PAINTED_RIPPLES))]
        if not len(seen):
            return
        x, y, size, phase, period = (values[seen] for values in self._data)
        age = (time / period + phase) % 1.0
        strength = np.sin(np.pi * age) ** 2 * 0.5
        xs = (x + 0.2 * size * age)[:, None] + POINTS * size[:, None]
        ys = y[:, None] + 0.035 * np.sin(POINTS * 7 + phase[:, None] * 6)
        _draw_ripples(screen, camera, xs, ys, strength, strength > 0.03)


def _draw_ripples(screen: pygame.Surface, camera: Camera, x: np.ndarray, y: np.ndarray, strength: np.ndarray,
                  visible: np.ndarray) -> None:
    """Draw every visible ripple as a thin bright line; x and y are given in cells."""
    x0, y0 = camera.world_to_screen(0, 0)
    sx, sy = x0 + x * camera.scale, y0 + y * camera.scale
    area = pygame.Rect(camera.viewport)
    visible = visible & (sx.min(axis=1) > area.left) & (sx.max(axis=1) < area.right - 1)
    visible &= (sy.min(axis=1) > area.top) & (sy.max(axis=1) < area.bottom - 1)

    lines = np.stack((sx, sy), axis=2)
    thickness = max(1, round(camera.scale / 30))
    chosen = np.flatnonzero(visible)
    if not len(chosen):
        return
    lines, strength = lines[chosen], strength[chosen, None]
    under = np.array([screen.get_at(middle)[:3] for middle in lines[:, 4].astype(int).tolist()])
    colors = np.rint(under + (np.array(HIGHLIGHT) - under) * strength).astype(int).tolist()
    for points, color in zip(lines.tolist(), colors):
        for extra in range(thickness):
            pygame.draw.aalines(screen, color, False, [(a, b + extra * 0.8) for a, b in points])
