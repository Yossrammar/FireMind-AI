"""Camera: converts between world coordinates (cells) and screen pixels.

`scale` is the number of screen pixels per cell and (`x`, `y`) is the world
point shown at the centre of the viewport.
"""

import math

from firemind.config import (BASE_CELL_PX, CAMERA_EASING, FIT_PADDING, MAX_CELL_PX)


class Camera:
    def __init__(self, world_cols: int, world_rows: int, viewport=(0, 0, 800, 600)):
        self.cols = world_cols
        self.rows = world_rows
        self.viewport = tuple(viewport)
        self.fit(animate=False)

    # --- Coordinate conversion ---------------------------------------------
    @property
    def _view_centre(self) -> tuple[float, float]:
        left, top, width, height = self.viewport
        return left + width / 2, top + height / 2

    def world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        cx, cy = self._view_centre
        return cx + (wx - self.x) * self.scale, cy + (wy - self.y) * self.scale

    def screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        cx, cy = self._view_centre
        return self.x + (sx - cx) / self.scale, self.y + (sy - cy) / self.scale

    def screen_to_cell(self, sx: float, sy: float) -> tuple[int, int] | None:
        """Cell (col, row) under a screen position, or None outside the viewport or map."""
        left, top, width, height = self.viewport
        if not (left <= sx < left + width and top <= sy < top + height):
            return None
        wx, wy = self.screen_to_world(sx, sy)
        col, row = math.floor(wx), math.floor(wy)
        return (col, row) if 0 <= col < self.cols and 0 <= row < self.rows else None

    # --- Zoom ----------------------------------------------------------------
    @property
    def min_scale(self) -> float:
        """Scale at which the whole map fits inside the viewport."""
        _, _, width, height = self.viewport
        return max(1.0, min((width - 2 * FIT_PADDING) / self.cols,
                            (height - 2 * FIT_PADDING) / self.rows))

    @property
    def max_scale(self) -> float:
        return max(MAX_CELL_PX, self.min_scale)

    @property
    def zoom_percent(self) -> float:
        return 100 * self.scale / BASE_CELL_PX

    @property
    def zoom_fraction(self) -> float:
        """Target zoom as 0..1. Logarithmic, so every slider step feels equal."""
        span = math.log(self.max_scale / self.min_scale)
        return math.log(self._target_scale / self.min_scale) / span if span else 0.0

    def set_zoom_fraction(self, fraction: float) -> None:
        fraction = min(max(fraction, 0.0), 1.0)
        self._zoom_to(self.min_scale * (self.max_scale / self.min_scale) ** fraction, self._view_centre)

    def zoom_by(self, factor: float, anchor: tuple[float, float] | None = None) -> None:
        """Zoom smoothly while keeping the world point under `anchor` in place."""
        self._zoom_to(self._target_scale * factor, anchor or self._view_centre)

    def _zoom_to(self, scale: float, anchor: tuple[float, float]) -> None:
        self._target_scale = min(max(scale, self.min_scale), self.max_scale)
        self._anchor = (anchor, self.screen_to_world(*anchor))
        self._target_centre = None

    # --- Movement --------------------------------------------------------------
    def pan(self, dx: float, dy: float) -> None:
        """Move the map by a number of screen pixels."""
        self._anchor = None
        self._target_centre = None
        self._target_scale = self.scale
        self.x -= dx / self.scale
        self.y -= dy / self.scale
        self._clamp()

    def fit(self, animate: bool = True) -> None:
        """Show the whole map."""
        self._go_to(self.min_scale, animate)

    def reset(self, animate: bool = True) -> None:
        """Return to 100 % zoom, centred on the map."""
        self._go_to(max(BASE_CELL_PX, self.min_scale), animate)

    def _go_to(self, scale: float, animate: bool) -> None:
        self._anchor = None
        self._target_scale = scale
        self._target_centre = (self.cols / 2, self.rows / 2)
        if not animate:
            self.scale = scale
            self.x, self.y = self._target_centre

    def set_world_size(self, cols: int, rows: int) -> None:
        """Use the dimensions of a new map and show all of it."""
        self.cols = cols
        self.rows = rows
        self.fit(animate=False)

    def set_viewport(self, viewport) -> None:
        """Adapt to a new viewport; a fitted map stays fitted."""
        was_fitted = self._target_scale <= self.min_scale * 1.001
        self.viewport = tuple(viewport)
        if was_fitted:
            self.fit(animate=False)
        else:
            self._anchor = None
            self.scale = min(max(self.scale, self.min_scale), self.max_scale)
            self._target_scale = self.scale
            self._clamp()

    @property
    def is_moving(self) -> bool:
        if self._target_centre and self._target_centre != (self.x, self.y):
            return True
        return self.scale != self._target_scale

    def update(self, dt: float) -> None:
        """Advance the zoom animation. Uses elapsed time, so speed is independent of FPS."""
        if not self.is_moving:
            return
        ease = 1 - math.exp(-CAMERA_EASING * dt)
        self.scale *= (self._target_scale / self.scale) ** ease
        if abs(self.scale / self._target_scale - 1) < 0.0005:
            self.scale = self._target_scale

        if self._anchor:
            (sx, sy), (wx, wy) = self._anchor
            cx, cy = self._view_centre
            self.x = wx - (sx - cx) / self.scale
            self.y = wy - (sy - cy) / self.scale
        elif self._target_centre:
            tx, ty = self._target_centre
            self.x += (tx - self.x) * ease
            self.y += (ty - self.y) * ease
            if math.hypot(tx - self.x, ty - self.y) * self.scale < 0.3:
                self.x, self.y = tx, ty
        self._clamp()

    def _clamp(self) -> None:
        """Camera boundaries: never scroll past the map; centre it when it is smaller."""
        _, _, width, height = self.viewport
        self.x = self._clamp_axis(self.x, width / 2 / self.scale, self.cols)
        self.y = self._clamp_axis(self.y, height / 2 / self.scale, self.rows)

    @staticmethod
    def _clamp_axis(value: float, half_view: float, size: float) -> float:
        # A small margin lets the map border be seen when zoomed in.
        margin = min(0.5, half_view)
        if 2 * half_view >= size + 2 * margin:
            return size / 2
        return min(max(value, half_view - margin), size - half_view + margin)
