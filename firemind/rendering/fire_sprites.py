"""Original procedural artwork for flames, smoke, embers and hotspots.

Everything is painted once with numpy and kept. Flames are short looping animations.
They are stored in many sizes ("levels"), each a little larger than the one before.
Drawing a flame only means choosing an image, never scaling one.
"""

import math
from collections.abc import Iterator
from functools import lru_cache

import numpy as np
import pygame

from firemind.utils.noise import smoothstep

HOT_VARIANTS = 6     # large flames with a yellow-white core
COOL_VARIANTS = 4    # small or dying flames: orange and red only
FLAME_VARIANTS = HOT_VARIANTS + COOL_VARIANTS
FLAME_FRAMES = 16    # each flame is a loop of this many images
FLAME_ASPECT = 0.80  # width / height of an image
FOOT = 0.90           # the flame stands on the ground at this part of its image height
SMOKE_VARIANTS = 2     # clouds of each tone
SMOKE_TONES = ((158, 153, 147), (104, 99, 95), (54, 50, 48))  # light, medium and dark grey
ALPHA_STEPS = 10     # smoke and embers fade in this many steps

LEVEL_RATIO = 1.17   # each level is 17 % larger; the step is hidden by the flickering
SMALLEST = 5.0       # height of level 0 in pixels
FLAME_LEVELS = 24    # largest flame: about 185 pixels

# Colour of a flame from its outer edge (0) to its core (1): position, (R, G, B, opacity).
FLAME_COLORS = (
    (0.00, (130, 10, 0, 0)),
    (0.14, (176, 22, 2, 52)),
    (0.30, (224, 50, 5, 140)),
    (0.48, (248, 94, 10, 205)),
    (0.66, (255, 152, 30, 232)),
    (0.84, (255, 210, 88, 246)),
    (1.00, (255, 246, 196, 252)),
)


def level_for(pixels):
    """Number of the flame level whose height is closest to `pixels` (works with arrays)."""
    level = np.log(np.maximum(pixels, 1e-3) / SMALLEST) / math.log(LEVEL_RATIO)
    return np.clip(np.rint(level), 0, FLAME_LEVELS - 1).astype(int)


def glow_size(diameter: float) -> int:
    """Round to steps of 12 %, so that zooming does not need new images for every pixel of size."""
    return max(4, round(1.12 ** round(math.log(max(diameter, 4)) / math.log(1.12))))


def _wrapped_noise(lattice: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth noise that repeats after one lattice size, so that an animation can loop."""
    rows, cols = lattice.shape
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = smoothstep(0, 1, x - left), smoothstep(0, 1, y - top)
    a, b = lattice[top % rows, left % cols], lattice[top % rows, (left + 1) % cols]
    c, d = lattice[(top + 1) % rows, left % cols], lattice[(top + 1) % rows, (left + 1) % cols]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _to_surface(rgba: np.ndarray) -> pygame.Surface:
    height, width = rgba.shape[:2]
    pixels = np.clip(rgba, 0, 255).round().astype(np.uint8).tobytes()
    return pygame.image.frombuffer(pixels, (width, height), "RGBA").convert_alpha()


def _colorize(heat: np.ndarray) -> np.ndarray:
    stops = [position for position, _ in FLAME_COLORS]
    return np.stack([np.interp(heat, stops, [color[i] for _, color in FLAME_COLORS]) for i in range(4)], axis=-1)


def _flame_loop(rng: np.random.Generator, height: int, hottest: float) -> list[np.ndarray]:
    """Images of one flame: a few tongues whose shape is torn by noise moving upwards."""
    width = round(height * FLAME_ASPECT)
    up = 1 - (np.arange(height) + 0.5)[:, None] / height        # 0 at the bottom, 1 at the top
    side = (np.arange(width) + 0.5)[None, :] / width * 1.7 - 0.85  # negative left, positive right
    up, side = np.broadcast_arrays(up, side)
    coarse, fine = rng.random((6, 7)), rng.random((12, 13))
    tongues = [(rng.uniform(-0.12, 0.12), rng.uniform(0.90, 0.99), rng.uniform(0.34, 0.44), rng.uniform(0, 1))]
    for direction in (-1, 1):
        tongues.append((direction * rng.uniform(0.26, 0.42), rng.uniform(0.45, 0.80), rng.uniform(0.20, 0.29),
                        rng.uniform(0, 1)))
    images = []
    for frame in range(FLAME_FRAMES):
        time = frame / FLAME_FRAMES
        # The noise moves up by exactly one lattice height per loop.
        sway = _wrapped_noise(coarse, side * 1.6 + 3, up * 3.2 - time * 6) - 0.5
        tear = _wrapped_noise(fine, side * 4.5 + 6, up * 6.5 - time * 12)
        heat = np.zeros_like(up)
        for centre, tall, wide, phase in tongues:
            swing = math.sin(math.tau * (time + phase))
            tall = tall * (0.90 + 0.10 * math.sin(math.tau * (2 * time + phase)))
            wide = wide * (1 + 0.10 * swing)
            x = side - centre * (1 - 0.35 * up) - (0.10 * swing + 0.95 * sway) * up ** 1.15
            body = np.clip(up / tall, 0, 1)
            # Round at the bottom, widest at a fifth of the height, pointed at the top.
            outline = wide * np.sqrt(np.clip(body / 0.20, 0, 1)) * (1 - body) ** 0.72 * 1.30
            across = 1 - (x / np.maximum(outline, 1e-3)) ** 2
            tongue = np.clip(across, 0, 1) * (1 - 0.72 * body) * (up < tall)
            heat += tongue ** 3  # a soft maximum: neighbouring tongues melt together
        heat = heat ** (1 / 3)
        heat = heat - 0.46 * tear * (0.42 + 0.75 * up) * (heat > 0)    # noise tears the tips more than the base
        heat *= 0.36 + 0.64 * smoothstep(0.02, 0.36, up)        # the hottest part floats above the ground
        image = _colorize(np.clip(heat * 1.62, 0, 1) * hottest)
        image[..., 3] *= smoothstep(0.0, 0.15, up)  # the foot fades into the ground
        images.append(image)
    return images


def _smoke_puff(rng: np.random.Generator, size: int) -> np.ndarray:
    """Opacity (0..1) of an irregular cloud made of several soft lobes."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
    cloud = np.zeros((size, size))
    for _ in range(9):
        angle, distance, radius = rng.uniform(0, math.tau), rng.uniform(0, 0.42), rng.uniform(0.26, 0.46)
        gap = np.hypot(x - math.cos(angle) * distance, y - math.sin(angle) * distance) / radius
        cloud += rng.uniform(0.5, 1.0) * np.exp(-gap * gap * 1.6)
    lattice = rng.random((16, 16))
    texture = 0.65 * _wrapped_noise(lattice, x * 2.6 + 8, y * 2.6 + 8) + 0.35 * _wrapped_noise(lattice, x * 6 + 8, y * 6 + 8)
    cloud = (1 - np.exp(-cloud)) * (0.45 + 0.85 * texture)
    return np.clip(cloud, 0, 1) * smoothstep(1.0, 0.55, np.hypot(x, y))


class FireSprites:
    """All fire artwork. Use `fire_sprites()`, which paints it only once."""

    def __init__(self):
        rng = np.random.default_rng(11)
        # flames[level][variant * FLAME_FRAMES + frame] = (image, x, y). Transparent margins are cut off,
        # because copying them costs time; x and y say where the rest belongs, seen from the foot.
        self.flames: list[list[tuple[pygame.Surface, int, int]]] = [[] for _ in range(FLAME_LEVELS)]
        self._puffs = [_smoke_puff(rng, 128) for _ in range(SMOKE_VARIANTS * len(SMOKE_TONES))]
        self._puff_surfaces: dict[tuple[int, int, int], pygame.Surface] = {}
        self._smoke: dict[tuple[int, int, int, int], pygame.Surface] = {}
        self._smoke_pixels = 0
        self._halos: dict[tuple[int, int], pygame.Surface] = {}
        self._dots: dict[tuple[int, int, int], pygame.Surface] = {}
        self._spots: dict[tuple[int, int, int], pygame.Surface] = {}
        self._spot_heat = [self._hotspot(rng, 48) for _ in range(6)]

    def paint_flames(self) -> Iterator[None]:
        """Paint one flame per step, so that the window stays responsive meanwhile."""
        for variant in range(len(self.flames[0]) // FLAME_FRAMES, FLAME_VARIANTS):
            rng = np.random.default_rng((11, variant))
            hottest = rng.uniform(0.92, 1.0) if variant < HOT_VARIANTS else rng.uniform(0.60, 0.74)
            for image in _flame_loop(rng, 160, hottest):
                master = _to_surface(image)
                for level, images in enumerate(self.flames):
                    height = SMALLEST * LEVEL_RATIO ** level
                    size = max(3, round(height * FLAME_ASPECT)), max(4, round(height))
                    images.append(self._trimmed(pygame.transform.smoothscale(master, size)))
            yield

    @staticmethod
    def _trimmed(image: pygame.Surface) -> tuple[pygame.Surface, int, int]:
        used = image.get_bounding_rect(min_alpha=8)
        width, height = image.get_size()
        return image.subsurface(used).copy(), used.left - width // 2, used.top - round(height * FOOT)

    def smoke(self, diameter: float, variant: int, tone: int, alpha: int) -> pygame.Surface:
        """A puff in one of ALPHA_STEPS strengths (1 .. ALPHA_STEPS); 10 is about half opaque."""
        level = max(0, round(math.log(max(diameter, 6) / 6) / math.log(1.16)))
        key = (level, variant, tone, alpha)
        image = self._smoke.get(key)
        if image is None:
            master = self._puff_surfaces.get(key[1:])
            if master is None:
                pixels = np.empty((128, 128, 4))
                pixels[..., :3] = SMOKE_TONES[tone]
                pixels[..., 3] = self._puffs[tone * SMOKE_VARIANTS + variant] * 150 * alpha / ALPHA_STEPS
                master = self._puff_surfaces[key[1:]] = _to_surface(pixels)
            size = round(6 * 1.16 ** level)
            if self._smoke_pixels > 12_000_000:  # limits the memory of this cache to about 50 MB
                self._smoke.clear()
                self._smoke_pixels = 0
            image = self._smoke[key] = pygame.transform.smoothscale(master, (size, size))
            self._smoke_pixels += size * size
        return image

    def halo(self, diameter: float, brightness: int) -> pygame.Surface:
        """Soft glow around a burning cell, drawn additively. It joins neighbouring flames."""
        diameter = glow_size(diameter)
        key = (diameter, brightness)
        image = self._halos.get(key)
        if image is None:
            y, x = (np.mgrid[0:128, 0:128] + 0.5) / 64 - 1
            glow = np.clip(1 - np.hypot(x, y), 0, 1) ** 1.6 * brightness / ALPHA_STEPS
            master = self._additive(glow, np.array((168.0, 58.0, 7.0)))
            image = self._halos[key] = pygame.transform.smoothscale(master, (diameter, diameter))
        return image

    def ember(self, diameter: int, color: int, alpha: int) -> pygame.Surface:
        """Glowing dot, drawn additively. `color`: 0 yellow (hot), 1 orange, 2 red (cooling)."""
        key = (diameter, color, alpha)
        image = self._dots.get(key)
        if image is None:
            size = diameter * 3  # the soft halo is three times as wide as the dot
            y, x = np.mgrid[0:size, 0:size] + 0.5 - size / 2
            gap = np.hypot(x, y) / (diameter / 2)
            glow = np.clip(1.35 - gap, 0, 1) + 0.30 * np.exp(-gap * gap * 0.55)
            tint = np.array(((255, 214, 120), (255, 138, 40), (226, 62, 16))[color], dtype=float)
            image = self._dots[key] = self._additive(np.clip(glow, 0, 1) * alpha / ALPHA_STEPS, tint)
        return image

    def hotspot(self, diameter: float, variant: int, brightness: int) -> pygame.Surface:
        """Irregular patch of glowing coals, drawn additively."""
        diameter = glow_size(diameter)
        key = (diameter, variant, brightness)
        image = self._spots.get(key)
        if image is None:
            heat = self._spot_heat[variant] * brightness / ALPHA_STEPS
            pixels = np.stack((heat * 255, heat ** 1.7 * 120, heat ** 3 * 40, np.full_like(heat, 255)), axis=-1)
            image = self._spots[key] = pygame.transform.smoothscale(_to_surface(pixels), (diameter, diameter))
        return image

    @staticmethod
    def _hotspot(rng: np.random.Generator, size: int) -> np.ndarray:
        y, x = (np.mgrid[0:size, 0:size] + 0.5) / size * 2 - 1
        lattice = rng.random((16, 16))
        veins = 1 - np.abs(_wrapped_noise(lattice, x * 3 + 8, y * 3 + 8) - 0.5) * 5
        coals = _wrapped_noise(lattice, x * 5.5 + 4, y * 5.5 + 4) ** 2 * 1.5
        falloff = smoothstep(1.0, 0.15, np.hypot(x, y))
        return np.clip(0.75 * np.clip(veins, 0, 1) + coals * 0.6 + 0.12, 0, 1) * falloff

    @staticmethod
    def _additive(strength: np.ndarray, tint: np.ndarray) -> pygame.Surface:
        """For BLEND_RGB_ADD: brightness is stored in the colour, because opacity is ignored."""
        return _to_surface(np.dstack((strength[..., None] * tint, np.full(strength.shape, 255.0))))


_library = lru_cache(maxsize=1)(FireSprites)


def prepare_fire_sprites() -> Iterator[None]:
    """Paint the artwork step by step. Does nothing if it already exists."""
    yield from _library().paint_flames()


def fire_sprites() -> FireSprites:
    for _ in prepare_fire_sprites():
        pass
    return _library()
