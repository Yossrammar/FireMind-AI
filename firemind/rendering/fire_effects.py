"""Animated fire: flames, light, hotspots, smoke and embers.

The effects only READ the simulation. They use their own random generator and their
own clock, so switching them off cannot change the course of a fire.

    simulation --(fire states)--> strength of flames and coals per cell --> pictures

The clock advances only when the application calls `update` with elapsed time, which
it does not do while the simulation is paused. Particles are created in fixed steps
of 1/30 s. The effects therefore look the same at every frame rate.
"""

import math
from functools import lru_cache
from time import perf_counter

import numpy as np
import pygame

from firemind.camera import Camera
from firemind.rendering.enlarging import enlarge_rows, used_parts
from firemind.rendering.fire_sprites import (ALPHA_STEPS, COOL_VARIANTS, FLAME_FRAMES, HOT_VARIANTS,
                                             SMOKE_VARIANTS, fire_sprites, glow_size, level_for)
from firemind.rendering.particles import LIFE, SIZE, STRENGTH, ParticlePool
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import ACTIVE_STATES, FireState
from firemind.world.terrain import Terrain
from firemind.world.world_map import WorldMap

STEP = 1 / 30             # seconds between two effect steps
FLAMES_PER_CELL = 4       # at most; fewer on thin vegetation, when zoomed out or under load
MAX_FLAMES = 900          # per frame
MAX_FLAME_PIXELS = 2.2e6  # total area of all flame images per frame
MAX_SMOKE = 150           # particle budgets for the whole map
MAX_EMBERS = 260
FADE_SECONDS = 0.16       # how quickly flames follow a change of the fire state
LIGHT_STEPS = 6           # frames over which a new light image is prepared ...
LIGHT_PAUSE = 1           # ... and frames before the next one is started
LIST_SECONDS = 1 / 40     # flames and particles are arranged anew after this time or when the zoom changes
GLOW_SECONDS = 1 / 20     # the same for the glow on the ground, which changes more slowly
LIGHT_COLOR = (158, 58, 8)
TARGET_MS = 7.5           # if a frame of fire takes longer, the number of flames and particles is reduced
LOWEST_QUALITY = 0.35

# How much there is to burn, from thin grass to closed forest.
FUEL = {Terrain.GRASS: 0.30, Terrain.BUSH: 0.52, Terrain.SPARSE_FOREST: 0.74, Terrain.DENSE_FOREST: 1.0}


class FireEffects:
    def __init__(self, world: WorldMap):
        self.enabled = True
        self.quality = 1.0  # 1 = full detail; adjusted by the measured drawing time
        self.sprites = fire_sprites()
        self.shape = rows, cols = world.terrain.shape
        rng = np.random.default_rng((world.seed, 5))  # only for the fixed arrangement of the flames
        self._choose_flames(rng)
        self.set_terrain(world.terrain)
        self._flicker = rng.uniform(5, 11, self.shape), rng.uniform(0, math.tau, self.shape)
        self.smoke = ParticlePool(MAX_SMOKE)
        self.embers = ParticlePool(MAX_EMBERS)
        self._visible = pygame.Rect(0, 0, cols, rows)
        self._cost = 0.0
        self._update_ms = 0.0
        self._changed = True
        self._simulation: FireSimulation | None = None
        self.clear()

    def set_terrain(self, terrain: np.ndarray) -> None:
        """Also used after an edit: other vegetation burns with larger or smaller flames."""
        self.fuel = np.zeros(self.shape, dtype=np.float32)
        for kind, amount in FUEL.items():
            self.fuel[terrain == kind] = amount
        self._place_flames()

    def _choose_flames(self, rng: np.random.Generator) -> None:
        """Choose fixed, irregular positions for the flames of every cell.

        They may lie slightly outside their cell, which hides the grid and joins neighbours."""
        rows, cols = self.shape
        # One flame per quarter of the cell, strongly shifted, in random order.
        quarter = np.argsort(rng.random((rows, cols, FLAMES_PER_CELL)), axis=2)
        self._wanted_dx = 0.27 + 0.46 * (quarter % 2) + rng.uniform(-0.36, 0.36, quarter.shape)
        self._wanted_dy = 0.30 + 0.46 * (quarter // 2) + rng.uniform(-0.34, 0.34, quarter.shape)
        self._size = rng.uniform(0.72, 1.28, quarter.shape)
        self._phase = rng.uniform(0, FLAME_FRAMES, quarter.shape)
        self._speed = rng.uniform(13, 21, quarter.shape)          # images per second
        self._pulse = rng.uniform(1.7, 4.3, quarter.shape)        # slow growing and shrinking
        self._variant = rng.integers(0, HOT_VARIANTS * COOL_VARIANTS, quarter.shape)
        # A flame appears when the density of its cell exceeds this value.
        self._rank = np.arange(FLAMES_PER_CELL) + rng.uniform(0, 1, quarter.shape)

    def _place_flames(self) -> None:
        """Next to water, roads, rocks, houses and firebreaks the flames are kept inside their cell."""
        rows, cols = self.shape
        burns = np.pad(self.fuel > 0, 1)
        corners = {(i, j): burns[1 + i:rows + 1 + i, 1 + j:cols + 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)}
        left = corners[0, -1] & corners[-1, -1] & corners[1, -1]
        right = corners[0, 1] & corners[-1, 1] & corners[1, 1]
        above = corners[-1, 0] & corners[-1, -1] & corners[-1, 1]
        below = corners[1, 0] & corners[1, -1] & corners[1, 1]
        self._dx = np.clip(self._wanted_dx, np.where(left, -0.1, 0.26)[..., None], np.where(right, 1.1, 0.74)[..., None])
        self._dy = np.clip(self._wanted_dy, np.where(above, 0.0, 0.34)[..., None], np.where(below, 1.1, 0.88)[..., None])

    def clear(self) -> None:
        """Remove everything at once: after a reset or for another simulation."""
        self.time = 0.0
        self._pending = 0.0
        self._drawn_time = 0.0
        self._version = -1
        self._state = None
        self._rng = np.random.default_rng(97)  # visual randomness only, never that of the simulation
        self.flame = np.zeros(self.shape, dtype=np.float32)  # present strength of the flames, 0..1
        self.coals = np.zeros(self.shape, dtype=np.float32)  # present strength of the red hotspots, 0..1
        self._flame_goal = np.zeros_like(self.flame)
        self._coals_goal = np.zeros_like(self.flame)
        self._sparking = np.zeros(self.shape, dtype=bool)
        self.smoke.clear()
        self.embers.clear()
        self._light: _Light | None = None
        self._next_light: _Light | None = None
        self._spare_image: pygame.Surface | None = None  # reused, because creating large images takes time
        self._light_age = 0
        self._lists: dict[str, tuple] = {}  # layer -> (time, camera position, images with positions)

    # --- Following the simulation ----------------------------------------------------------
    def update(self, seconds: float, simulation: FireSimulation) -> None:
        """Advance the animation by `seconds` (0 while paused) and look for changed cells."""
        if not self.enabled:
            return
        start, before = perf_counter(), self._version
        self._follow(simulation)
        self.time += seconds
        self._pending += seconds
        while self._pending >= STEP - 1e-9:
            self._pending = max(0.0, self._pending - STEP)
            self._step(self.time - self._pending)
        # A cell ignited while paused must appear at once; otherwise the lists are renewed soon anyway.
        self._changed = self._version != before and seconds == 0
        self._update_ms = (perf_counter() - start) * 1000

    def _follow(self, simulation: FireSimulation) -> None:
        if simulation is self._simulation and simulation.version == self._version:
            return
        state = simulation.state
        if self._state is not None:
            # Fire never makes a cell unburned again, so this can only be a reset.
            restarted = ((self._state != FireState.UNBURNED) & (state == FireState.UNBURNED)).any()
            if simulation is not self._simulation or restarted:
                self.clear()
        new = (state == FireState.IGNITING) & (self.flame == 0)
        self._simulation, self._version, self._state = simulation, simulation.version, state.copy()

        p, ticks = simulation.parameters, simulation.ticks_in_state
        igniting, burning, smoldering = (state == s for s in ACTIVE_STATES)
        growth = np.clip(ticks / p.igniting_ticks, 0, 1)
        burned = np.clip(ticks / simulation.burning_ticks, 0, 1)
        cooling = np.clip(ticks / p.smoldering_ticks, 0, 1)
        self._flame_goal = np.select(
            [igniting, burning, smoldering],
            [0.26 + 0.20 * growth, np.interp(burned, (0, 0.25, 0.6, 1), (0.66, 1, 0.95, 0.58)), 0.30 * (1 - cooling)],
            0.0).astype(np.float32)
        self._coals_goal = np.select([burning, smoldering], [0.5 * burned, 1 - 0.55 * cooling], 0.0).astype(np.float32)
        self._sparking = igniting
        self.flame[new] = 0.24  # visible at once, even if the simulation is paused

    # --- One effect step ----------------------------------------------------------------------
    def _step(self, now: float) -> None:
        follow = 1 - math.exp(-STEP / FADE_SECONDS)
        for present, goal in ((self.flame, self._flame_goal), (self.coals, self._coals_goal)):
            present += (goal - present) * follow
            present[(goal == 0) & (present < 0.02)] = 0
        intensity = self.flame * (0.35 + 0.65 * self.fuel)
        self._emit_smoke(now, 1.5 * intensity + 0.55 * self.coals * self.fuel)
        self._emit_embers(now, 1.5 * intensity * self.fuel + 6.0 * self._sparking)

    def _choose_cells(self, rate: np.ndarray, most_per_second: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Pick source cells at random. `rate` is the wanted number of particles per cell and second.

        When all cells together want more than the budget allows, all are reduced equally.
        Returns rows, columns and how many times the budget was exceeded.
        """
        rate = rate.copy()
        view = self._visible
        outside = np.ones(self.shape, dtype=bool)
        outside[max(0, view.top):max(0, view.bottom), max(0, view.left):max(0, view.right)] = False
        rate[outside] *= 0.2  # most of the budget goes to what the user sees
        total = float(rate.sum())
        if total <= 0:
            return np.empty(0, int), np.empty(0, int), 0.0
        count = self._rng.poisson(min(total, most_per_second) * STEP)
        picked = np.searchsorted(np.cumsum(rate), self._rng.random(count) * total)
        rows, cols = np.unravel_index(np.minimum(picked, rate.size - 1), self.shape)
        return rows, cols, total / most_per_second

    def _emit_smoke(self, now: float, rate: np.ndarray) -> None:
        rows, cols, excess = self._choose_cells(rate, self.quality * MAX_SMOKE / 3.5)
        n, rng = len(rows), self._rng
        if n == 0:
            return
        strength = np.clip(rate[rows, cols] / 1.5, 0.25, 1)
        larger = min(1.6, max(1.0, excess ** 0.25))  # fewer but larger clouds over a big fire
        life = rng.uniform(2.4, 4.6, n)
        table = np.column_stack((
            cols + rng.uniform(0.2, 0.8, n), rows + rng.uniform(-0.7, 0.0, n), np.zeros(n), life,
            rng.uniform(0.7, 1.35, n), rng.uniform(0.15, 0.65, n), rng.uniform(0.04, 0.18, n), rng.uniform(0, math.tau, n),
            rng.uniform(0.75, 1.25, n) * larger * (0.7 + 0.5 * strength), strength))
        # The variant also contains the tone: strong fires make darker smoke.
        tone = np.clip(np.rint(strength * 1.3 + rng.uniform(-0.9, 0.7, n)), 0, 2).astype(int)
        self.smoke.add(now, table, rng.integers(0, SMOKE_VARIANTS, n) + SMOKE_VARIANTS * tone)

    def _emit_embers(self, now: float, rate: np.ndarray) -> None:
        rows, cols, _ = self._choose_cells(rate, self.quality * MAX_EMBERS / 1.3)
        n, rng = len(rows), self._rng
        if n == 0:
            return
        spark = self._sparking[rows, cols]  # sparks are faster and die sooner than embers
        table = np.column_stack((
            cols + rng.uniform(0.15, 0.85, n), rows + rng.uniform(0.0, 0.8, n), np.zeros(n),
            np.where(spark, rng.uniform(0.35, 0.8, n), rng.uniform(0.8, 2.0, n)),
            np.where(spark, rng.uniform(1.2, 2.4, n), rng.uniform(0.7, 1.9, n)),
            np.where(spark, rng.uniform(-0.9, 0.9, n), rng.uniform(-0.25, 0.75, n)),
            rng.uniform(0.05, 0.28, n), rng.uniform(0, math.tau, n),
            rng.uniform(0.06, 0.13, n), rng.uniform(0.55, 1.0, n)))
        self.embers.add(now, table, np.zeros(n, dtype=int))

    # --- Drawing ---------------------------------------------------------------------------------
    def draw(self, screen: pygame.Surface, camera: Camera, ash_ms: float = 0.0, renew_light: bool = True) -> None:
        """`renew_light=False` postpones the start of a new light image to a less busy frame. `ash_ms` is the
        time already spent on the ash of this frame; it counts towards the time budget."""
        if not self.enabled:
            return
        start = perf_counter()
        left, top, width, height = camera.viewport
        x0, y0 = camera.screen_to_world(left, top)
        x1, y1 = camera.screen_to_world(left + width, top + height)
        self._visible = pygame.Rect(math.floor(x0) - 1, math.floor(y0) - 1,
                                    math.ceil(x1) - math.floor(x0) + 2, math.ceil(y1) - math.floor(y0) + 4)
        # Light and glow stop at the border of the map.
        map_left, map_top = camera.world_to_screen(0, 0)
        whole = pygame.Rect(round(map_left), round(map_top), round(camera.cols * camera.scale), round(camera.rows * camera.scale))
        outer_clip = screen.get_clip()
        screen.set_clip(whole.clip(outer_clip))
        self._draw_light(screen, camera, renew_light)
        for arrange in (self._arrange_ground_glow, self._arrange_flames, self._arrange_embers, self._arrange_smoke):
            screen.blits(self._recent(arrange, camera), False)
        screen.set_clip(outer_clip)
        if self.time != self._drawn_time:  # a paused picture must not change at all
            self._adjust_quality((perf_counter() - start) * 1000 + self._update_ms + ash_ms)
        self._drawn_time = self.time

    def _recent(self, arrange, camera: Camera) -> list:
        """The list of images made by `arrange`, reused while it is still up to date.

        Flames show 13 to 21 images per second, so a new arrangement for every frame would be
        wasted work. The layers become outdated in different frames, which spreads the work.
        """
        zoom, corner = (camera.scale, camera.viewport), camera.world_to_screen(0, 0)
        made, old_zoom, old_corner, images = self._lists.get(arrange.__name__, (-1.0, None, corner, []))
        lifetime = GLOW_SECONDS if arrange == self._arrange_ground_glow else LIST_SECONDS
        if old_zoom != zoom or not 0 <= self.time - made < lifetime or self._changed:
            images = arrange(camera)
            self._lists[arrange.__name__] = self.time, zoom, corner, images
        elif corner != old_corner:  # panning only shifts the images
            dx, dy = round(corner[0] - old_corner[0]), round(corner[1] - old_corner[1])
            return [(image, (x + dx, y + dy), *rest) for image, (x, y), *rest in images]
        return images

    def _adjust_quality(self, milliseconds: float) -> None:
        """Slowly reduce or restore the detail, depending on the measured time."""
        self._cost += (milliseconds - self._cost) * 0.05
        if self._cost > TARGET_MS:
            self.quality = max(LOWEST_QUALITY, self.quality - 0.006)
        elif self._cost < 0.75 * TARGET_MS:
            self.quality = min(1.0, self.quality + 0.003)

    def _cells(self, field: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of the visible cells where the field exceeds the threshold."""
        view = self._visible.clip((0, 0, self.shape[1], self.shape[0]))
        rows, cols = np.nonzero(field[view.top:view.bottom, view.left:view.right] > threshold)
        return rows + view.top, cols + view.left

    def _draw_light(self, screen: pygame.Surface, camera: Camera, renew: bool) -> None:
        """Soft orange light around the fire, brightest where many cells burn.

        One value per cell is blurred and enlarged smoothly, so no cell borders are visible.
        Enlarging is spread over LIGHT_STEPS frames; until then the previous light is shown.
        """
        ratio = camera.scale / self._light.scale if self._light else 0
        if camera.is_moving and 0.88 < ratio < 1.14 and ratio != 1:
            self._next_light = None  # zooming: the light is so soft that a slightly wrong size is invisible
        elif ratio != 1:
            self._next_light = self._spare_image = None
            self._light = _Light.of(self, camera)  # needed completely in this frame
            if self._light:
                self._light.enlarge(LIGHT_STEPS)
        elif self._next_light:
            self._next_light.enlarge(1)
            if self._next_light.done == LIGHT_STEPS:
                self._spare_image = self._light.image
                self._light, self._next_light, self._light_age = self._next_light, None, LIGHT_PAUSE
        elif self._light_age > 0:
            self._light_age -= 1
        elif renew:
            self._next_light = _Light.of(self, camera)
            if self._next_light is None:  # the last flame is gone
                self._light = None
        if self._light:
            x, y = camera.world_to_screen(*self._light.centre)
            x, y = round(x - self._light.image.get_width() / 2), round(y - self._light.image.get_height() / 2)
            screen.blits([(self._light.image, (x + part.left, y + part.top), part, pygame.BLEND_RGB_ADD)
                          for part in self._light.parts], False)

    def light_field(self) -> tuple[np.ndarray, int, int] | None:
        """Brightness 0..1 per cell around the visible fire, with the column and row of its corner."""
        rows, cols = self._cells(np.maximum(self.flame, self.coals), 0.01)
        if len(rows) == 0:
            return None
        speed, phase = self._flicker
        flicker = 1 + 0.16 * np.sin(self.time * speed + phase) + 0.10 * np.sin(self.time * speed * 1.7 + 2 * phase)
        source = (self.flame * (0.35 + 0.65 * self.fuel) + 0.22 * self.coals) * flicker
        # The affected cells plus a border in which the light fades to zero.
        border = len(BLUR) // 2 + 2
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        field = np.pad(source[r0:r1, c0:c1], border)
        field = _blur_matrix(field.shape[0]) @ field @ _blur_matrix(field.shape[1])
        # Keep only what can be seen, plus some cells for panning until the next light image.
        view = self._visible.inflate(6, 6).clip((c0 - border, r0 - border, field.shape[1], field.shape[0]))
        field = field[view.top - r0 + border:view.bottom - r0 + border, view.left - c0 + border:view.right - c0 + border]
        if min(field.shape) < 2:
            return None
        # The centre of a cell is half a cell away from its corner.
        return 1 - np.exp(-2.1 * field), view.left + 0.5, view.top + 0.5

    def _arrange_ground_glow(self, camera: Camera) -> list:
        return self._hotspots(camera) + self._halos(camera)

    def _hotspots(self, camera: Camera) -> list:
        """Red glowing coals."""
        rows, cols = self._cells(self.coals, 0.04)
        if len(rows) == 0:
            return []
        x, y = camera.world_to_screen(cols + self._dx[rows, cols, 0] * 0.6 + 0.2, rows + self._dy[rows, cols, 0] * 0.6 + 0.2)
        size = glow_size(camera.scale * 1.25)
        speed, phase = self._flicker
        glow = self.coals[rows, cols] * (0.55 + 0.45 * self.fuel[rows, cols])
        glow = glow * (0.88 + 0.12 * np.sin(self.time * speed[rows, cols] * 0.6 + phase[rows, cols]))
        steps = np.clip(np.rint(glow * ALPHA_STEPS), 1, ALPHA_STEPS).astype(int)
        variants = self._variant[rows, cols, 0] % 6
        spot, half = self.sprites.hotspot, size / 2
        return [(spot(size, v, s), (px - half, py - half), None, pygame.BLEND_RGB_ADD)
                for px, py, v, s in zip(x.tolist(), y.tolist(), variants.tolist(), steps.tolist())]

    def _arrange_flames(self, camera: Camera) -> list:
        rows, cols = self._cells(self.flame, 0.02)
        if len(rows) == 0:
            return []
        strength, fuel = self.flame[rows, cols, None], self.fuel[rows, cols, None]
        detail = float(np.interp(camera.scale, (10, 34), (0.62, 1.0)))  # fewer, larger flames when zoomed out
        density = (1.7 + 2.5 * fuel) * detail * (0.4 + 0.6 * self.quality)
        density = density * min(1.0, MAX_FLAMES * self.quality / float(density.sum()))
        # Near its threshold a flame is small, so flames grow and shrink instead of popping up.
        presence = np.clip((density - self._rank[rows, cols]) * 2.5, 0, 1)
        pulse = 1 + 0.17 * np.sin(self.time * self._pulse[rows, cols] + self._phase[rows, cols])
        flame_height = (0.62 + 1.08 * fuel) * (0.30 + 0.95 * strength) * self._size[rows, cols] * pulse * presence
        height = flame_height * (1.25 - 0.25 * detail) * camera.scale
        # When the flames together are too large to be drawn in time, the least important ones shrink away.
        area = float((height ** 2).sum()) * 0.4
        if area > MAX_FLAME_PIXELS * self.quality:
            keep = MAX_FLAME_PIXELS * self.quality / area
            height = height * np.clip((density * keep - self._rank[rows, cols]) * 2.5, 0, 1)
        cell, number = np.nonzero(height > 4)
        if len(cell) == 0:
            return []
        rows, cols, height = rows[cell], cols[cell], height[cell, number]
        place = rows, cols, number
        x, y = camera.world_to_screen(cols + self._dx[place], rows + self._dy[place])
        frame = (self.time * self._speed[place] + self._phase[place]).astype(int) % FLAME_FRAMES
        # Weak flames have no bright core.
        hot = self.flame[rows, cols] * (0.45 + 0.55 * self.fuel[rows, cols]) * self._size[place] > 0.50
        choice = self._variant[place]
        variant = np.where(hot, choice % HOT_VARIANTS, HOT_VARIANTS + choice % COOL_VARIANTS)
        image = variant * FLAME_FRAMES + frame
        level = level_for(height)
        order = np.argsort(y, kind="stable")  # nearer flames cover farther ones
        flames, blits = self.sprites.flames, []
        for px, py, a, b in zip(np.rint(x[order]).astype(int).tolist(), np.rint(y[order]).astype(int).tolist(),
                                level[order].tolist(), image[order].tolist()):
            picture, dx, dy = flames[a][b]
            blits.append((picture, (px + dx, py + dy)))
        return blits

    def _halos(self, camera: Camera) -> list:
        """One glow per burning cell. Overlapping halos add up, so dense fire becomes one bright front."""
        rows, cols = self._cells(self.flame, 0.05)
        if len(rows) == 0:
            return []
        fuel = self.fuel[rows, cols]
        speed, phase = self._flicker
        glow = self.flame[rows, cols] * (0.55 + 0.45 * fuel)
        glow = glow * (0.86 + 0.14 * np.sin(self.time * speed[rows, cols] + phase[rows, cols]))
        steps = np.clip(np.rint(glow * ALPHA_STEPS), 1, ALPHA_STEPS).astype(int)
        # Two sizes and irregular centres hide the grid.
        small, large = glow_size(2.0 * camera.scale), glow_size(2.7 * camera.scale)
        sizes = np.where(self._size[rows, cols, 0] > 1, large, small)
        x, y = camera.world_to_screen(cols + self._dx[rows, cols, 1], rows + self._dy[rows, cols, 1] - 0.35)
        halo = self.sprites.halo
        return [(halo(d, s), (px - d / 2, py - d / 2), None, pygame.BLEND_RGB_ADD)
                for px, py, d, s in zip(x.tolist(), y.tolist(), sizes.tolist(), steps.tolist())]

    def _arrange_embers(self, camera: Camera) -> list:
        alive, x, y, age = self.embers.positions(self.time)
        if len(alive) == 0:
            return []
        table = self.embers.data[alive]
        twinkle = 0.8 + 0.2 * np.sin(self.time * 17 + alive)
        steps = np.rint(table[:, STRENGTH] * twinkle * np.clip((1 - age) * 1.8, 0, 1) * ALPHA_STEPS).astype(int)
        size = np.clip(np.rint(table[:, SIZE] * camera.scale), 1, 9).astype(int)
        color = np.minimum(age * 3, 2).astype(int)
        px, py = camera.world_to_screen(x, y)
        dot = self.sprites.ember
        return [(dot(s, c, a), (sx - 1.5 * s, sy - 1.5 * s), None, pygame.BLEND_RGB_ADD)
                for sx, sy, s, c, a in zip(px.tolist(), py.tolist(), size.tolist(), color.tolist(), steps.tolist())
                if a > 0]

    def _arrange_smoke(self, camera: Camera) -> list:
        alive, x, y, age = self.smoke.positions(self.time)
        if len(alive) == 0:
            return []
        table = self.smoke.data[alive]
        # Appears quickly, then fades slowly while the cloud keeps growing.
        opacity = np.minimum(age * 3.5, 1) * (1 - age) ** 1.1 * (0.55 + 0.45 * table[:, STRENGTH])
        steps = np.rint(opacity * ALPHA_STEPS).astype(int)
        diameter = np.minimum(table[:, SIZE] * (0.9 + 2.0 * np.sqrt(age)) * camera.scale, 260)
        px, py = camera.world_to_screen(x, y)
        area = pygame.Rect(camera.viewport)
        puff, blits = self.sprites.smoke, []
        for sx, sy, d, v, a in zip(px.tolist(), py.tolist(), diameter.tolist(), self.smoke.variant[alive].tolist(), steps.tolist()):
            if a > 0 and area.left - d < sx < area.right + d and area.top - d < sy < area.bottom + d:
                image = puff(d, v % SMOKE_VARIANTS, v // SMOKE_VARIANTS, a)
                blits.append((image, (sx - image.get_width() / 2, sy - image.get_height() / 2)))
        return blits


class _Light:
    """One light image, enlarged step by step from one value per cell."""

    def __init__(self, field: np.ndarray, corner: tuple[float, float], scale: float, spare: pygame.Surface | None):
        self.scale, self.done = scale, 0
        self.rows, cols = field.shape[0] - 1, field.shape[1] - 1  # the last row and column are only for blending
        self.centre = corner[0] + cols / 2, corner[1] + self.rows / 2
        pixels = (field[..., None] * LIGHT_COLOR).astype(np.uint8)
        self._small = pygame.image.frombuffer(pixels.tobytes(), field.shape[::-1], "RGB").convert()
        size = round(cols * scale), round(self.rows * scale)
        self.image = spare if spare and spare.get_size() == size else pygame.Surface(size)
        self.parts = used_parts(pixels[:-1, :-1, 0] > 0, scale)

    @classmethod
    def of(cls, effects: FireEffects, camera: Camera) -> "_Light | None":
        found = effects.light_field()
        return cls(found[0], found[1:], camera.scale, effects._spare_image) if found else None

    def enlarge(self, steps: int) -> None:
        for _ in range(steps):
            first, last = (self.rows * k // LIGHT_STEPS for k in (self.done, self.done + 1))
            enlarge_rows(self._small, self.image, self.scale, first, last)
            self.done += 1


BLUR = np.exp(-0.5 * (np.arange(-6, 7) / 2.1) ** 2)
BLUR /= BLUR.sum()


@lru_cache(maxsize=256)
def _blur_matrix(size: int) -> np.ndarray:
    """Multiplying a table by this matrix replaces every value by a weighted average of its neighbours."""
    distance = np.abs(np.subtract.outer(np.arange(size), np.arange(size)))
    reach = len(BLUR) // 2
    return np.where(distance <= reach, BLUR[reach + np.minimum(distance, reach)], 0).astype(np.float32)
