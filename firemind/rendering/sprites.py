"""Original procedural artwork for trees, bushes, rocks, houses and the bridge.

Sprites are painted once at start-up, SS times larger than needed, and then
shrunk. Light always comes from the top left.
"""

import math
import random
from dataclasses import dataclass
from functools import lru_cache

import pygame

from firemind.config import WORLD_CELL_PX
from firemind.rendering.palettes import MIXED, PALETTES, Palette
from firemind.utils.drawing import blank, blur, lerp_color, shade, shrink, thick_line
from firemind.world.environment import Environment
from firemind.world.generator import VARIANTS
from firemind.world.world_map import House, Species

SS = 3  # supersampling factor
LIGHT_ANGLE = math.radians(225)  # direction towards the light (screen y points down)

TREE_RADIUS = (0.40, 0.50, 0.61)  # canopy radius in cells for sizes 0, 1, 2
BUSH_RADIUS = (0.17, 0.22, 0.28)
ROCK_RADIUS = (0.20, 0.28, 0.37)

VARIANT_TONE = (0.92, 1.0, 1.07, 0.98)
ROOFS = ((178, 84, 62), (156, 72, 58), (92, 108, 124), (166, 116, 72), (118, 88, 78), (190, 104, 66))
WALLS = ((226, 214, 190), (212, 200, 178), (232, 224, 208), (200, 184, 160))


class SpriteLibrary:
    """All reusable sprites of one environment, indexed by kind, size and variant."""

    def __init__(self, palette: Palette = MIXED):
        self.palette = palette
        rng = random.Random(7)  # fixed: all environments share the same shapes
        cell = WORLD_CELL_PX
        self.trees = {
            (kind, size, variant): (_conifer if kind >= Species.PINE else _broadleaf)(
                TREE_RADIUS[size] * cell, palette.canopy[kind], VARIANT_TONE[variant], rng)
            for kind in Species for size in range(3) for variant in range(VARIANTS)
        }
        self.bushes = {(size, variant): _bush(BUSH_RADIUS[size] * cell, variant, palette, rng)
                       for size in range(3) for variant in range(VARIANTS)}
        self.rocks = {(size, variant): _rock(ROCK_RADIUS[size] * cell, palette, rng)
                      for size in range(3) for variant in range(VARIANTS)}
        self.tufts = [_grass_tuft(palette.tufts, rng) for _ in range(14)]
        self.flowers = [_flower(color) for color in palette.flowers]


@lru_cache(maxsize=None)
def sprite_library(environment: Environment) -> SpriteLibrary:
    """Sprites are painted the first time an environment is used and then kept."""
    return SpriteLibrary(PALETTES[environment])


# --- Vegetation ----------------------------------------------------------------

def _broadleaf(radius: float, colors, tone: float, rng: random.Random) -> pygame.Surface:
    """Cloud-shaped crown: a dark silhouette covered by ever smaller, brighter leaf clumps."""
    dark, middle, bright = (shade(c, tone) for c in colors)
    r = radius * SS
    size = int(r * 2.5)
    centre = size / 2
    canvas = blank(size, size, dark)

    outline = shade(dark, 0.72)
    lobes = rng.randint(8, 11)
    turn = rng.random() * math.tau
    crown = [(0.0, 0.0, 0.72)]
    for i in range(lobes):
        angle = turn + i * math.tau / lobes + rng.uniform(-0.15, 0.15)
        distance = rng.uniform(0.56, 0.66)
        crown.append((math.cos(angle) * distance, math.sin(angle) * distance, rng.uniform(0.30, 0.38)))
    for color, grow in ((outline, 0.045), (dark, 0.0)):
        for x, y, lobe in crown:
            pygame.draw.circle(canvas, color, (centre + x * r, centre + y * r), (lobe + grow) * r)

    layers = 7
    for layer in range(layers):
        t = layer / (layers - 1)
        color = lerp_color(dark, middle, t * 1.7) if t < 0.59 else lerp_color(middle, bright, (t - 0.59) / 0.41)
        reach = 0.84 - 0.40 * t       # later layers stay closer to the lit side
        clump = 0.21 - 0.125 * t
        for _ in range(int(16 + 16 * t)):
            angle = rng.random() * math.tau
            distance = reach * math.sqrt(rng.random())
            x = centre + (math.cos(angle) * distance - 0.24 * t) * r
            y = centre + (math.sin(angle) * distance - 0.24 * t) * r
            pygame.draw.circle(canvas, shade(color, rng.uniform(0.92, 1.08)), (x, y),
                               clump * r * rng.uniform(0.75, 1.2))
    return shrink(canvas, SS)


def _conifer(radius: float, colors, tone: float, rng: random.Random) -> pygame.Surface:
    """Seen from above a conifer is a stack of star-shaped branch rings."""
    dark, middle, bright = (shade(c, tone) for c in colors)
    r = radius * SS
    size = int(r * 2.4)
    centre = pygame.Vector2(size / 2, size / 2)
    canvas = blank(size, size, dark)

    rings = 5
    for ring in range(rings):
        t = ring / (rings - 1)
        spikes = 13 - ring
        outer = r * (1.0 - 0.80 * t)
        turn = rng.random() * math.tau
        middle_point = centre + pygame.Vector2(-0.10, -0.10) * r * t  # the tip leans to the light
        base = lerp_color(dark, middle, 0.25 + 0.75 * t)
        for i in range(spikes):
            angle = turn + i * math.tau / spikes
            half = math.tau / spikes * 0.62
            tip = middle_point + pygame.Vector2(outer * rng.uniform(0.86, 1.04), 0).rotate_rad(angle)
            left = middle_point + pygame.Vector2(outer * 0.62, 0).rotate_rad(angle - half)
            right = middle_point + pygame.Vector2(outer * 0.62, 0).rotate_rad(angle + half)
            facing = 0.5 + 0.5 * math.cos(angle - LIGHT_ANGLE)
            lit = lerp_color(shade(base, 0.78), lerp_color(base, bright, 0.75), facing)
            # Each branch has a bright and a shaded half, which gives it volume.
            pygame.draw.polygon(canvas, shade(lit, 0.80), (middle_point, left, tip))
            pygame.draw.polygon(canvas, lit, (middle_point, right, tip))
    pygame.draw.circle(canvas, bright, centre + pygame.Vector2(-0.10, -0.10) * r, 0.05 * r)
    return shrink(canvas, SS)


def _bush(radius: float, variant: int, palette: Palette, rng: random.Random) -> pygame.Surface:
    bush = _broadleaf(radius, palette.bushes[variant], 1.0, rng)
    if variant == 2:  # one variant carries berries
        centre = bush.get_width() / 2
        for _ in range(6):
            offset = pygame.Vector2(radius * 0.6 * math.sqrt(rng.random()), 0).rotate(rng.uniform(0, 360))
            pygame.draw.circle(bush, palette.berries, (centre + offset.x, centre + offset.y), 1.6)
    return bush


def _grass_tuft(colors, rng: random.Random) -> pygame.Surface:
    canvas = blank(18 * SS, 14 * SS, (70, 100, 44))
    for _ in range(rng.randint(4, 7)):
        x = rng.uniform(5, 13) * SS
        tip = (x + rng.uniform(-4, 4) * SS, rng.uniform(1, 6) * SS)
        color = lerp_color(*colors, rng.random())
        pygame.draw.polygon(canvas, color, ((x - 0.8 * SS, 13 * SS), tip, (x + 0.8 * SS, 13 * SS)))
    return shrink(canvas, SS)


def _flower(color) -> pygame.Surface:
    canvas = blank(8 * SS, 8 * SS, color)
    for i in range(5):
        offset = pygame.Vector2(2 * SS, 0).rotate(i * 72)
        pygame.draw.circle(canvas, color, offset + (4 * SS, 4 * SS), 1.5 * SS)
    pygame.draw.circle(canvas, (222, 164, 52), (4 * SS, 4 * SS), 1.1 * SS)
    return shrink(canvas, SS)


# --- Rocks -----------------------------------------------------------------------

def _rock(radius: float, palette: Palette, rng: random.Random) -> pygame.Surface:
    """Irregular stone: side facets shaded by direction around a brighter top face."""
    r = radius * SS
    size = int(r * 2.5)
    centre = pygame.Vector2(size / 2, size / 2)
    base = lerp_color(*palette.rocks, rng.random())
    canvas = blank(size, size, shade(base, 0.5))

    count = rng.randint(7, 9)
    angles = [(i + rng.uniform(-0.3, 0.3)) * math.tau / count for i in range(count)]
    squash = rng.uniform(0.74, 0.92)
    outer = []
    for angle in angles:
        length = r * rng.uniform(0.84, 1.08)
        outer.append(centre + pygame.Vector2(math.cos(angle) * length, math.sin(angle) * length * squash))
    top = [centre + (p - centre) * rng.uniform(0.52, 0.66) + pygame.Vector2(-0.09, -0.12) * r for p in outer]

    pygame.draw.polygon(canvas, shade(base, 0.42), [centre + (p - centre) * 1.06 for p in outer])
    for i in range(count):
        j = (i + 1) % count
        facing = math.cos((angles[i] + angles[i - count + 1]) / 2 - LIGHT_ANGLE) if j else \
            math.cos(angles[i] + math.pi / count - LIGHT_ANGLE)
        pygame.draw.polygon(canvas, shade(base, 0.82 + 0.30 * facing), (outer[i], outer[j], top[j], top[i]))
    pygame.draw.polygon(canvas, shade(base, 1.24), top)
    # A crack and a few moss spots break up the flat top.
    crack = [top[0].lerp(top[count // 2], t) + pygame.Vector2(rng.uniform(-1, 1), rng.uniform(-1, 1)) * r * 0.09
             for t in (0.15, 0.45, 0.8)]
    pygame.draw.lines(canvas, shade(base, 0.88), False, crack, SS)
    for _ in range(rng.randint(2, 5)):
        spot = centre + pygame.Vector2(r * rng.uniform(0.2, 0.7), 0).rotate(rng.uniform(20, 200))
        pygame.draw.circle(canvas, palette.moss, spot, r * rng.uniform(0.05, 0.10))
    return shrink(canvas, SS)


# --- Buildings ---------------------------------------------------------------------

@dataclass(frozen=True)
class HouseLook:
    """Colours and measures of a painted house (in SS-times enlarged pixels), used to paint its ruin."""
    roof: tuple[int, int, int]
    wall: tuple[int, int, int]
    ridge_horizontal: bool
    left: float
    right: float
    top: float
    eave: float
    bottom: float
    chimney: tuple[float, float]


def paint_house(house: House) -> pygame.Surface:
    return paint_house_with_look(house)[0]


def paint_house_with_look(house: House) -> tuple[pygame.Surface, HouseLook]:
    """A house seen from above and slightly from the south: tiled roof plus front wall."""
    rng = random.Random(house.style)
    unit = WORLD_CELL_PX * SS
    width, height = house.cols * unit, house.rows * unit
    roof_color, wall_color = rng.choice(ROOFS), rng.choice(WALLS)
    canvas = blank(width, height, shade(roof_color, 0.5))

    margin = 0.14 * unit
    wall_height = 0.42 * unit
    left, right = margin, width - margin
    top, bottom = margin, height - margin * 0.6
    eave = bottom - wall_height
    _paint_wall(canvas, left + 0.09 * unit, right - 0.09 * unit, eave, bottom, wall_color, roof_color, rng)

    ridge_horizontal = house.cols > house.rows or (house.cols == house.rows and rng.random() < 0.5)
    if ridge_horizontal:
        _paint_hip_roof(canvas, left, right, top, eave + 0.08 * unit, roof_color, rng)
    else:
        _paint_gable_roof(canvas, left, right, top, eave + 0.08 * unit, roof_color, rng)

    chimney = left + (right - left) * rng.choice((0.26, 0.72)), top + (eave - top) * 0.30
    _paint_chimney(canvas, *chimney, unit)
    look = HouseLook(roof_color, wall_color, ridge_horizontal, left, right, top, eave, bottom, chimney)
    return shrink(canvas, SS), look


def _paint_wall(canvas, left, right, top, bottom, color, roof_color, rng) -> None:
    unit = WORLD_CELL_PX * SS
    pygame.draw.rect(canvas, shade(color, 0.86), (left, top, right - left, bottom - top))
    pygame.draw.rect(canvas, (112, 106, 98), (left, bottom - 0.06 * unit, right - left, 0.06 * unit))
    door_width = 0.24 * unit
    middle = (left + right) / 2
    pygame.draw.rect(canvas, shade(roof_color, 0.55),
                     (middle - door_width / 2, top + 0.11 * unit, door_width, bottom - top - 0.11 * unit))
    pygame.draw.circle(canvas, (232, 200, 120), (middle + door_width * 0.28, bottom - 0.14 * unit), 0.022 * unit)
    # Windows are spread evenly on both sides of the door.
    side = middle - door_width / 2 - left
    windows = max(1, int(side / (0.5 * unit)))
    for start in (left, middle + door_width / 2):
        for i in range(windows):
            x = start + side * (i + 0.5) / windows
            frame = pygame.Rect(0, 0, 0.23 * unit, 0.19 * unit)
            frame.center = (x, top + 0.215 * unit)
            pygame.draw.rect(canvas, (246, 242, 232), frame)
            glass = frame.inflate(-0.06 * unit, -0.06 * unit)
            pygame.draw.rect(canvas, (255, 214, 130) if rng.random() < 0.35 else (92, 126, 142), glass)
            pygame.draw.line(canvas, (246, 242, 232), glass.midtop, glass.midbottom, SS)
    # Shadow cast by the roof edge onto the wall.
    shadow = blank(int(right - left), int(0.15 * unit))
    shadow.fill((20, 18, 24, 95))
    canvas.blit(shadow, (left, top))


def _paint_tiles(canvas, polygon, color, rng, horizontal: bool) -> None:
    """Fill a roof face with rows of slightly different tiles, clipped to the polygon."""
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    x0, y0 = int(min(xs)), int(min(ys))
    width, height = int(max(xs)) - x0 + 1, int(max(ys)) - y0 + 1
    face = blank(width, height, color)
    face.fill(color)
    row_size, tile = 7 * SS, 6 * SS
    long_side, short_side = (width, height) if horizontal else (height, width)
    for row in range(short_side // row_size + 1):
        for i in range(-1, long_side // tile + 1):
            start = i * tile + (row % 2) * tile // 2
            box = (start, row * row_size, tile, row_size) if horizontal else (row * row_size, start, row_size, tile)
            pygame.draw.rect(face, shade(color, rng.uniform(0.93, 1.07)), box)
        edge = (row + 1) * row_size
        ends = ((0, edge), (width, edge)) if horizontal else ((edge, 0), (edge, height))
        pygame.draw.line(face, shade(color, 0.80), *ends, SS)
    mask = blank(width, height)
    mask.fill((255, 255, 255, 0))
    pygame.draw.polygon(mask, (255, 255, 255, 255), [(x - x0, y - y0) for x, y in polygon])
    face.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    canvas.blit(face, (x0, y0))


def _paint_hip_roof(canvas, left, right, top, bottom, color, rng) -> None:
    """Horizontal ridge with four sloping faces."""
    middle = top + (bottom - top) * 0.47
    inset = (bottom - top) * 0.42
    a, b = (left + inset, middle), (right - inset, middle)
    corners = (left, top), (right, top), (right, bottom), (left, bottom)
    _paint_tiles(canvas, (corners[0], corners[1], b, a), shade(color, 1.10), rng, True)
    _paint_tiles(canvas, (corners[3], corners[2], b, a), shade(color, 0.86), rng, True)
    _paint_tiles(canvas, (corners[0], a, corners[3]), shade(color, 1.20), rng, False)
    _paint_tiles(canvas, (corners[1], b, corners[2]), shade(color, 0.70), rng, False)
    ridge = shade(color, 1.36)
    for corner, end in zip(corners, (a, b, b, a)):
        thick_line(canvas, shade(color, 1.12), corner, end, 2.2 * SS)
    thick_line(canvas, ridge, a, b, 3.4 * SS)
    pygame.draw.line(canvas, shade(color, 0.55), corners[3], corners[2], 2 * SS)


def _paint_gable_roof(canvas, left, right, top, bottom, color, rng) -> None:
    """Vertical ridge with a bright western and a shaded eastern face."""
    middle = (left + right) / 2
    _paint_tiles(canvas, ((left, top), (middle, top), (middle, bottom), (left, bottom)),
                 shade(color, 1.14), rng, False)
    _paint_tiles(canvas, ((middle, top), (right, top), (right, bottom), (middle, bottom)),
                 shade(color, 0.78), rng, False)
    thick_line(canvas, shade(color, 1.36), (middle, top + 2 * SS), (middle, bottom - 2 * SS), 3.4 * SS)
    for y in (top, bottom):
        pygame.draw.line(canvas, shade(color, 0.55), (left, y), (right, y), 2 * SS)


def _paint_chimney(canvas, x, y, unit) -> None:
    size = 0.20 * unit
    shadow = blank(int(size * 2), int(size * 1.7))
    pygame.draw.polygon(shadow, (15, 12, 16, 90), ((0, size * 0.6), (size, 0), (size * 1.9, size), (size, size * 1.6)))
    canvas.blit(shadow, (x + size * 0.2, y + size * 0.2))
    pygame.draw.rect(canvas, (146, 92, 76), (x, y, size, size))
    pygame.draw.rect(canvas, (196, 172, 156), (x, y, size, size), int(0.045 * unit))
    pygame.draw.rect(canvas, (44, 38, 38), (x + size * 0.28, y + size * 0.28, size * 0.44, size * 0.44))


def paint_bridge(length: float, width: float) -> pygame.Surface:
    """Horizontal bridge deck (sizes in world pixels); the renderer rotates it into place."""
    pad = 6 * SS
    long, wide = int(length * SS), int(width * SS)
    canvas = blank(long + 2 * pad, wide + 2 * pad, (70, 66, 62))
    deck = pygame.Rect(pad, pad, long, wide)
    pygame.draw.rect(canvas, (104, 106, 108), deck)
    for x in range(deck.left, deck.right, 16 * SS):  # expansion joints
        pygame.draw.line(canvas, (92, 94, 96), (x, deck.top), (x, deck.bottom), SS)
    for x in range(deck.left + 8 * SS, deck.right - 20 * SS, 34 * SS):  # centre line
        pygame.draw.rect(canvas, (238, 206, 120), (x, deck.centery - 1.7 * SS, 17 * SS, 3.4 * SS))
    rail = 7 * SS
    for y, light in ((deck.top - rail // 2, 1.08), (deck.bottom - rail // 2, 0.92)):
        pygame.draw.rect(canvas, (74, 68, 62), (deck.left, y + 2 * SS, long, rail))
        pygame.draw.rect(canvas, shade((186, 174, 154), light), (deck.left, y, long, rail - SS))
        for x in range(deck.left, deck.right, 22 * SS):  # stone posts
            pygame.draw.rect(canvas, shade((210, 198, 176), light), (x, y - SS, 6 * SS, rail + 2 * SS))
    return shrink(canvas, SS)


def soft_shadow(sprite: pygame.Surface, alpha: int, strength: int = 5) -> pygame.Surface:
    """Blurred black silhouette of a sprite."""
    shadow = sprite.copy()
    shadow.fill((0, 0, 0, alpha), special_flags=pygame.BLEND_RGBA_MULT)
    padded = blank(sprite.get_width() + 4 * strength, sprite.get_height() + 4 * strength)
    padded.blit(shadow, (2 * strength, 2 * strength))
    return blur(padded, strength)
