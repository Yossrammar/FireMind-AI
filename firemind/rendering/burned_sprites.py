"""Original procedural artwork for what a wildfire leaves behind.

Charred trees, fallen logs, stumps, burned bushes, debris, and damaged and destroyed houses.
Painted like the healthy sprites: SS times larger, then shrunk, with light from the top left.
"""

import math
import random
from functools import lru_cache

import numpy as np
import pygame

from firemind.config import WORLD_CELL_PX
from firemind.rendering.sprites import (BUSH_RADIUS, SS, TREE_RADIUS, HouseLook, SpriteLibrary, _paint_chimney,
                                        _paint_tiles, paint_house_with_look)
from firemind.utils.drawing import blank, blur, lerp_color, shade, shrink, thick_line
from firemind.world.world_map import House, Species

Vector = pygame.Vector2

BLACK = (25, 22, 21)       # outlines and deep cracks
CHAR = (54, 48, 45)        # burned wood
CHAR_LIGHT = (124, 115, 107)  # edge facing the light, dusted with ash
WOOD = (120, 98, 78)       # broken wood inside a trunk
SOOT = (30, 26, 25)

SNAGS = 6                  # variants of standing dead trees per type and size
LOGS = 14                  # each lies in another direction


class BurnedSprites:
    """Burned objects. They look the same in every environment, so one set is enough."""

    def __init__(self):
        rng = random.Random(23)
        cell = WORLD_CELL_PX
        # snags[is_conifer, size][variant]
        self.snags = {(conifer, size): [(_burned_conifer if conifer else _burned_broadleaf)(radius * cell, rng)
                                        for _ in range(SNAGS)]
                      for conifer in (False, True) for size, radius in enumerate(TREE_RADIUS)}
        self.logs = [_log(rng.uniform(0.95, 1.45) * cell, math.pi * (i + rng.uniform(0.1, 0.9)) / LOGS, rng)
                     for i in range(LOGS)]
        self.stumps = [_stump(rng.uniform(0.11, 0.15) * cell, rng) for _ in range(6)]
        self.bushes = [[_burned_bush(radius * cell, rng) for _ in range(4)] for radius in BUSH_RADIUS]
        self.twigs = [_twigs(rng) for _ in range(12)]
        self.chunks = [_chunks(rng) for _ in range(8)]
        self.tufts = [_burned_tuft(rng) for _ in range(12)]
        self.ash = [_ash_patch(rng.uniform(0.35, 0.65) * cell, rng) for _ in range(8)]


@lru_cache(maxsize=1)
def burned_sprites() -> BurnedSprites:
    return BurnedSprites()


# --- Healthy plants while they burn ---------------------------------------------------

# Per visual stage: how brown the plant is (0..1), its brightness and its opacity.
WITHERING = {1: (0.35, 0.94, 1.0), 2: (0.80, 0.62, 1.0), 3: (1.0, 0.36, 1.0), 4: (1.0, 0.24, 0.72), 5: (1.0, 0.20, 0.34)}
BROWN = np.array((1.28, 0.94, 0.62), dtype=np.float32)


def withered(sprite: pygame.Surface, stage: int) -> pygame.Surface:
    """The healthy crown losing its green, turning black and finally falling apart."""
    brown, brightness, opacity = WITHERING[stage]
    result = sprite.copy()
    pixels = pygame.surfarray.pixels3d(result)
    colors = pixels.astype(np.float32)
    gray = colors @ np.array((0.35, 0.50, 0.15), dtype=np.float32)
    colors += (gray[..., None] * BROWN - colors) * brown
    pixels[:] = np.clip(colors * brightness, 0, 255).astype(np.uint8)
    del pixels  # unlocks the surface
    if opacity < 1:
        result.fill((255, 255, 255, round(255 * opacity)), special_flags=pygame.BLEND_RGBA_MULT)
    return result


@lru_cache(maxsize=None)
def withered_library(sprites: SpriteLibrary) -> dict[tuple[int, int], pygame.Surface]:
    """withered() for every tree and bush of an environment: (id of the healthy sprite, stage) -> image."""
    return {(id(sprite), stage): withered(sprite, stage)
            for sprite in (*sprites.trees.values(), *sprites.bushes.values()) for stage in WITHERING}


# --- Trees ----------------------------------------------------------------------------

def _trimmed(image: pygame.Surface) -> pygame.Surface:
    """Cut off empty margins, because copying them costs time. The centre stays the centre."""
    width, height = image.get_size()
    used = image.get_bounding_rect()
    dx, dy = min(used.left, width - used.right), min(used.top, height - used.bottom)
    return image.subsurface((dx, dy, max(1, width - 2 * dx), max(1, height - 2 * dy))).copy()


def _grow(rng: random.Random, start: Vector, angle: float, length: float, width: float, depth: int, limbs: list) -> None:
    """Collect the pieces (start, end, width) of a crooked branch that forks `depth` times."""
    position, direction = Vector(start), angle
    pieces = 3
    for piece in range(pieces):
        direction += rng.uniform(-0.28, 0.28)
        end = position + Vector(length / pieces, 0).rotate_rad(direction)
        limbs.append((position, end, width * (1 - 0.22 * piece)))
        position = end
        if depth and piece and rng.random() < 0.85:
            _grow(rng, position, direction + rng.choice((-1, 1)) * rng.uniform(0.45, 0.95), length * rng.uniform(0.4, 0.6),
                  width * 0.58, depth - 1, limbs)


def _paint_limbs(canvas: pygame.Surface, limbs, tone: float = 1.0) -> None:
    """Dark outline first, then charred wood, then a thin light edge on the lit side."""
    for start, end, width in limbs:
        thick_line(canvas, BLACK, start, end, width + 1.3 * SS)
    for start, end, width in limbs:
        thick_line(canvas, shade(CHAR, tone), start, end, max(width, SS))
    for start, end, width in limbs:
        if width > 1.1 * SS:
            shift = Vector(-0.24, -0.24) * width
            thick_line(canvas, shade(CHAR_LIGHT, tone), start + shift, end + shift, max(0.24 * width, 0.7 * SS))


def _trunk(centre: Vector, r: float, height: float, width: float, rng: random.Random) -> list:
    """Pieces of a slightly crooked standing trunk, from the ground to its broken top.

    Dead trees are drawn standing, like the front walls of the houses: seen from straight above
    a bare trunk would only be a dot. The tree stays centred on its original place.
    """
    lean = rng.uniform(-0.16, 0.16)
    foot, pieces, count = centre + Vector(0, 0.72 * r), [], 6
    for i in range(count):
        end = foot + Vector(lean + rng.uniform(-0.07, 0.07), -1) * (height / count)
        pieces.append((foot, end, width * (1 - 0.68 * i / count)))
        foot = end
    return pieces


def _finish_tree(canvas: pygame.Surface, trunk: list, limbs: list, rng: random.Random) -> pygame.Surface:
    """Roots, branches, trunk and a splintered top."""
    foot, width = trunk[0][0], trunk[0][2]
    roots = [(foot, foot + Vector(side * width * rng.uniform(0.7, 1.3), width * rng.uniform(0.1, 0.5)), width * 0.5)
             for side in (-1, 1)]
    _paint_limbs(canvas, roots + limbs, rng.uniform(0.85, 1.1))
    _paint_limbs(canvas, trunk, rng.uniform(0.95, 1.2))
    for start, end, wide in trunk:  # cracks and glossy charcoal plates in the bark
        point = start.lerp(end, rng.random())
        thick_line(canvas, BLACK, point - Vector(wide * 0.1, 0), point + Vector(wide * 0.42, wide * 0.2), 0.8 * SS)
    top, wide = trunk[-1][1], trunk[-1][2]
    pygame.draw.polygon(canvas, lerp_color(WOOD, CHAR_LIGHT, rng.random()),
                        (top + Vector(-0.5, 0.3) * wide, top + Vector(-0.1, -1.1) * wide, top + Vector(0.5, 0.2) * wide))
    return _trimmed(shrink(canvas, SS))


def _burned_broadleaf(radius: float, rng: random.Random) -> pygame.Surface:
    """Charred trunk with a few strong forked branches; some trees lost all of them."""
    r = radius * SS
    size = int(r * 2.7)
    canvas = blank(size, size, BLACK)
    snapped = rng.random() < 0.3
    trunk = _trunk(Vector(size / 2, size / 2), r, r * (rng.uniform(0.7, 1.0) if snapped else rng.uniform(1.25, 1.5)),
                   r * rng.uniform(0.21, 0.27), rng)
    limbs: list = []
    for i, (start, end, width) in enumerate(trunk[2:] if not snapped else trunk[3:5]):
        for side in rng.sample((-1, 1), rng.randint(1, 2)):
            angle = -math.pi / 2 + side * rng.uniform(0.45, 1.05)
            length = r * rng.uniform(0.42, 0.78) * (0.45 if snapped else 1 - 0.08 * i)
            _grow(rng, start.lerp(end, rng.random()), angle, length, width * 0.52, 0 if snapped else 2, limbs)
    return _finish_tree(canvas, trunk, limbs, rng)


def _burned_conifer(radius: float, rng: random.Random) -> pygame.Surface:
    """Tall straight pole with short, bare, slightly hanging branches that get shorter towards the top."""
    r = radius * SS
    size = int(r * 2.7)
    canvas = blank(size, size, BLACK)
    height = r * rng.uniform(1.45, 1.75)
    trunk = _trunk(Vector(size / 2, size / 2 + 0.1 * r), r, height, r * rng.uniform(0.15, 0.19), rng)
    limbs = []
    count = rng.randint(9, 13)
    for i in range(count):
        part = 0.24 + 0.70 * i / count
        if rng.random() < 0.2:
            continue  # broken off
        start, end, _ = trunk[min(int(part * len(trunk)), len(trunk) - 1)]
        root = start.lerp(end, part * len(trunk) % 1)
        side = 1 if i % 2 else -1
        length = r * (0.62 * (1 - part) + 0.12) * rng.uniform(0.6, 1.15)
        tip = root + Vector(side * length, length * rng.uniform(-0.15, 0.35))
        limbs.append((root, tip, 0.050 * r))
        if length > 0.25 * r:
            middle = root.lerp(tip, 0.6)
            limbs.append((middle, middle + Vector(side * 0.5, rng.choice((-0.6, 0.7))) * length * 0.35, 0.034 * r))
    return _finish_tree(canvas, trunk, limbs, rng)


def lying_shadow(image: pygame.Surface, size: int) -> tuple[pygame.Surface, float, float]:
    """Silhouette of a standing dead tree laid on the ground, away from the light.

    Returns the image and the position of its centre relative to the tree, in cells.
    """
    turned = pygame.transform.rotozoom(image, -128, 0.92)  # upright -> towards the bottom right
    reach = TREE_RADIUS[size]
    return turned, 0.62 * reach, (0.72 + 0.44) * reach


def _stump(radius: float, rng: random.Random) -> pygame.Surface:
    r = radius * SS
    size = int(r * 3.4)
    centre = Vector(size / 2, size / 2)
    canvas = blank(size, size, BLACK)
    limbs = []
    for _ in range(rng.randint(3, 5)):  # roots
        end = centre + Vector(r * rng.uniform(1.0, 1.65), 0).rotate(rng.uniform(0, 360))
        limbs.append((centre, end, rng.uniform(0.2, 0.42) * r))
    _paint_limbs(canvas, limbs, 0.8)
    # Splintered, slanting break: bark, broken wood, black rot.
    pygame.draw.polygon(canvas, BLACK, _blob(centre, r * 1.1, rng, 0.16))
    pygame.draw.polygon(canvas, CHAR, _blob(centre, r * 0.92, rng, 0.14))
    pygame.draw.polygon(canvas, lerp_color(CHAR, WOOD, rng.uniform(0.25, 0.7)), _blob(centre - Vector(0.10, 0.10) * r, r * 0.66, rng, 0.3))
    pygame.draw.polygon(canvas, SOOT, _blob(centre + Vector(0.14, 0.12) * r, r * 0.34, rng, 0.4))
    return _trimmed(shrink(canvas, SS))


def _log(length: float, angle: float, rng: random.Random) -> pygame.Surface:
    """Fallen trunk with cracked bark and the stubs of its branches."""
    length *= SS
    size = int(length * 1.12)
    centre = Vector(size / 2, size / 2)
    canvas = blank(size, size, BLACK)
    axis = Vector(1, 0).rotate_rad(angle)
    side = axis.rotate(90)
    width = 0.115 * length
    root, tip = centre - axis * length * 0.42, centre + axis * length * 0.42
    limbs = []
    for _ in range(rng.randint(4, 6)):
        start = root.lerp(tip, rng.uniform(0.35, 0.95))
        out = (axis * 0.7 + side * rng.choice((-1, 1))).normalize()
        limbs.append((start, start + out * length * rng.uniform(0.08, 0.17), 0.026 * length))
    _paint_limbs(canvas, limbs)

    def trunk(color, shift, scale):
        points = [root + side * width * 0.5 * scale, tip + side * width * 0.24 * scale,
                  tip - side * width * 0.24 * scale, root - side * width * 0.5 * scale]
        pygame.draw.polygon(canvas, color, [p + shift for p in points])

    light = Vector(-0.13, -0.13) * width
    trunk(BLACK, Vector(0, 0), 1.34)
    trunk(CHAR, Vector(0, 0), 1.0)
    trunk(lerp_color(CHAR, CHAR_LIGHT, 0.65), light, 0.45)
    for _ in range(9):  # cracks across the bark
        point = root.lerp(tip, rng.uniform(0.05, 0.9))
        thick_line(canvas, BLACK, point - side * width * 0.32, point + side * width * 0.28 + axis * width * 0.2, 0.7 * SS)
    for spread in (-0.42, 0.0, 0.40):  # torn, splintered end
        thick_line(canvas, BLACK, root + side * width * spread, root + side * width * spread * 1.3 - axis * width * rng.uniform(0.3, 0.9), width * 0.24)
        thick_line(canvas, lerp_color(CHAR, WOOD, rng.uniform(0.1, 0.6)), root + side * width * spread,
                   root + side * width * spread * 1.2 - axis * width * rng.uniform(0.1, 0.6), width * 0.12)
    return _trimmed(shrink(canvas, SS))


# --- Bushes and small debris ------------------------------------------------------------

def _burned_bush(radius: float, rng: random.Random) -> pygame.Surface:
    """Thin blackened stems standing in a little ash."""
    r = radius * SS
    size = int(r * 2.9)
    centre = Vector(size / 2, size / 2)
    canvas = blank(size, size, (112, 106, 100))
    for _ in range(14):
        spot = centre + Vector(r * 0.75 * math.sqrt(rng.random()), 0).rotate(rng.uniform(0, 360))
        pygame.draw.circle(canvas, (*lerp_color(SOOT, (142, 136, 130), rng.random()), 90), spot, r * rng.uniform(0.18, 0.36))
    canvas = blur(canvas, 4)
    limbs: list = []
    count, foot = rng.randint(7, 10), centre + Vector(0, 0.45 * r)
    for i in range(count):
        angle = -math.pi / 2 + (i / (count - 1) - 0.5) * 2.1 + rng.uniform(-0.2, 0.2)
        _grow(rng, foot + Vector((i / (count - 1) - 0.5) * 0.7 * r, rng.uniform(-0.12, 0.12) * r), angle,
              r * rng.uniform(0.6, 1.25), 0.10 * r, 1, limbs)
    _paint_limbs(canvas, limbs)
    return _trimmed(shrink(canvas, SS))


def _twigs(rng: random.Random) -> pygame.Surface:
    canvas = blank(30 * SS, 30 * SS, BLACK)
    limbs: list = []
    for _ in range(rng.randint(1, 3)):
        start = Vector(rng.uniform(8, 22), rng.uniform(8, 22)) * SS
        _grow(rng, start, rng.random() * math.tau, rng.uniform(6, 13) * SS, 1.5 * SS, 1, limbs)
    _paint_limbs(canvas, limbs, rng.uniform(0.8, 1.2))
    return _trimmed(shrink(canvas, SS))


def _chunks(rng: random.Random) -> pygame.Surface:
    """Crumbs of charcoal."""
    canvas = blank(26 * SS, 26 * SS, BLACK)
    for _ in range(rng.randint(4, 8)):
        centre = Vector(rng.gauss(13, 4.5), rng.gauss(13, 4.5)) * SS
        r = rng.uniform(0.7, 1.9) * SS
        pygame.draw.circle(canvas, BLACK, centre + Vector(0.35, 0.35) * r, r * 1.15)
        pygame.draw.circle(canvas, lerp_color(CHAR, CHAR_LIGHT, rng.random() * 0.7), centre, r)
    return _trimmed(shrink(canvas, SS))


def _burned_tuft(rng: random.Random) -> pygame.Surface:
    """What remains of a grass tuft: short stalks, black at the bottom, some still straw-coloured."""
    canvas = blank(18 * SS, 14 * SS, (60, 48, 38))
    for _ in range(rng.randint(4, 8)):
        x = rng.uniform(4, 14) * SS
        tip = (x + rng.uniform(-3.5, 3.5) * SS, rng.uniform(4, 9.5) * SS)
        color = lerp_color((46, 38, 33), (172, 142, 92), rng.random() ** 1.6)
        pygame.draw.polygon(canvas, color, ((x - 0.8 * SS, 13 * SS), tip, (x + 0.8 * SS, 13 * SS)))
    return _trimmed(shrink(canvas, SS))


def _ash_patch(radius: float, rng: random.Random) -> pygame.Surface:
    """Very soft, pale and irregular deposit of ash."""
    size = int(radius * 2.4)
    canvas = blank(size, size, (158, 153, 147))
    for _ in range(9):
        spot = Vector(size / 2, size / 2) + Vector(radius * 0.6 * math.sqrt(rng.random()), 0).rotate(rng.uniform(0, 360))
        pygame.draw.circle(canvas, (158, 153, 147, rng.randint(26, 64)), spot, radius * rng.uniform(0.18, 0.42))
    return blur(canvas, 5)


# --- Houses -------------------------------------------------------------------------------

def _blob(centre: Vector, radius: float, rng: random.Random, roughness: float = 0.3) -> list[Vector]:
    """Irregular closed outline."""
    count = 11
    return [centre + Vector(radius * rng.uniform(1 - roughness, 1 + roughness), 0).rotate(i * 360 / count) for i in range(count)]


def paint_damaged_house(house: House, seed) -> pygame.Surface:
    """The same house with burned holes in the roof, soot at its edges and blackened windows."""
    rng = random.Random(f"{seed}")
    sprite, look = paint_house_with_look(house)
    unit = WORLD_CELL_PX * SS
    marks = blank(sprite.get_width() * SS, sprite.get_height() * SS, SOOT)
    left, right, top, bottom, eave = look.left, look.right, look.top, look.bottom, look.eave

    soot = blank(*marks.get_size(), SOOT)
    for _ in range(7):  # smoke stains creep in from the edges
        x, y = rng.uniform(left, right), rng.uniform(top, eave)
        if rng.random() < 0.5:
            x = rng.choice((left, right))
        else:
            y = rng.choice((top, eave))
        for radius, alpha in ((0.46, 70), (0.30, 95)):
            pygame.draw.polygon(soot, (*SOOT, alpha), _blob(Vector(x, y), radius * unit, rng))
    marks.blit(blur(soot, 14), (0, 0))

    for i in range(3 if house.cols * house.rows > 4 else 2):  # holes with the burned rafters below
        centre = Vector(left + (right - left) * (i + rng.uniform(0.3, 0.7)) / (3 if house.cols * house.rows > 4 else 2),
                        rng.uniform(top + 0.32 * unit, eave - 0.28 * unit))
        radius = rng.uniform(0.17, 0.27) * unit
        pygame.draw.polygon(marks, (52, 42, 37, 215), _blob(centre, radius * 1.42, rng))
        hole = _blob(centre, radius, rng, 0.42)
        pygame.draw.polygon(marks, (22, 19, 19), hole)
        for shift in (-0.45, 0.05, 0.55):
            shift += rng.uniform(-0.12, 0.12)
            offset, along = (Vector(shift * radius, 0), Vector(rng.uniform(-3, 3) * SS, radius * rng.uniform(0.4, 0.8))) if look.ridge_horizontal \
                else (Vector(0, shift * radius), Vector(radius * rng.uniform(0.4, 0.8), rng.uniform(-3, 3) * SS))
            thick_line(marks, (88, 72, 60), centre + offset - along, centre + offset + along, 1.6 * SS)
    for _ in range(house.cols * 3):  # soot above the windows and doors
        x = rng.uniform(left + 0.1 * unit, right - 0.1 * unit)
        pygame.draw.polygon(marks, (*SOOT, 185), _blob(Vector(x, eave + 0.18 * unit), 0.14 * unit, rng))
    marks = shrink(marks, SS)
    # Marks only where the house is: multiply with its opacity.
    shape = sprite.copy()
    shape.fill((255, 255, 255, 0), special_flags=pygame.BLEND_RGBA_MAX)
    marks.blit(shape, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
    sprite.blit(marks, (0, 0))
    return sprite


def paint_ruin(house: House, seed) -> pygame.Surface:
    """Foundation, remains of the walls, collapsed roof and rubble on the original footprint."""
    rng = random.Random(f"{seed}")
    _, look = paint_house_with_look(house)
    unit = WORLD_CELL_PX * SS
    canvas = blank(house.cols * unit, house.rows * unit, SOOT)
    left, right, top, bottom = look.left + 0.05 * unit, look.right - 0.05 * unit, look.top + 0.05 * unit, look.bottom
    width, height = right - left, bottom - top

    def inside(margin: float = 0.12) -> Vector:
        return Vector(rng.uniform(left + margin * unit, right - margin * unit),
                      rng.uniform(top + margin * unit, bottom - margin * unit))

    # Foundation slab and burned floor.
    pygame.draw.rect(canvas, (72, 67, 63), (left - 3 * SS, top - 3 * SS, width + 6 * SS, height + 6 * SS), border_radius=3 * SS)
    pygame.draw.rect(canvas, (128, 121, 113), (left, top, width, height))
    pygame.draw.rect(canvas, (60, 53, 49), (left + 0.07 * unit, top + 0.07 * unit, width - 0.14 * unit, height - 0.14 * unit))
    for _ in range(house.cols * house.rows * 9):
        color = rng.choice(((40, 35, 33), (50, 44, 41), (76, 66, 58), (96, 89, 83)))
        pygame.draw.polygon(canvas, color, _blob(inside(0.2), rng.uniform(0.05, 0.17) * unit, rng))

    _collapsed_roof(canvas, look, (left, top, right, bottom), inside, rng)
    _broken_walls(canvas, look, (left, top, right, bottom), rng)
    _paint_chimney(canvas, look.chimney[0], look.chimney[1], unit)
    soot = blank(round(0.20 * unit), round(0.20 * unit))
    soot.fill((*SOOT, 95))
    canvas.blit(soot, look.chimney)

    # Rubble in the colours of the old house, densest near the walls.
    pieces = [shade(look.roof, 0.62), shade(look.roof, 0.42), lerp_color(look.wall, SOOT, 0.45), CHAR, (96, 90, 85)]
    for _ in range(house.cols * house.rows * 17):
        centre = inside(-0.04)
        if rng.random() < 0.45:
            centre.y = rng.choice((top, bottom)) + rng.uniform(-0.05, 0.12) * unit
        r = rng.uniform(0.016, 0.050) * unit
        turn = rng.uniform(0, 360)
        shape = [Vector(r * rng.uniform(0.7, 1.2), 0).rotate(turn + k * 90) for k in range(4)]
        pygame.draw.polygon(canvas, BLACK, [centre + p * 1.15 + Vector(0.4, 0.4) * r for p in shape])
        pygame.draw.polygon(canvas, shade(rng.choice(pieces), rng.uniform(0.85, 1.2)), [centre + p for p in shape])
    return shrink(canvas, SS)


def _collapsed_roof(canvas, look: HouseLook, box, inside, rng: random.Random) -> None:
    """Sunken pieces of tiled roof between broken, charred rafters."""
    unit = WORLD_CELL_PX * SS
    left, top, right, bottom = box
    for x, y in ((0.24, 0.27), (0.76, 0.30), (0.30, 0.70), (0.72, 0.72)):  # what is left of the roof
        if rng.random() < 0.22:
            continue
        centre = Vector(left + (right - left) * (x + rng.uniform(-0.06, 0.06)), top + (bottom - top) * (y + rng.uniform(-0.06, 0.06)))
        reach = Vector((right - left) * rng.uniform(0.13, 0.22), (bottom - top) * rng.uniform(0.13, 0.21))
        outline = [centre + Vector(p.x * reach.x, p.y * reach.y) for p in _blob(Vector(0, 0), 1.0, rng, 0.35)]
        pygame.draw.polygon(canvas, BLACK, [p + Vector(0.045, 0.055) * unit for p in outline])
        _paint_tiles(canvas, outline, shade(lerp_color(look.roof, (66, 52, 45), rng.uniform(0.48, 0.74)), rng.uniform(0.85, 1.15)),
                     rng, look.ridge_horizontal)
    # Rafters ran at right angles to the ridge; they fell more or less in that direction.
    main = 0 if look.ridge_horizontal else 90
    for number in range(round((right - left) * (bottom - top) / unit**2 * 1.9) + 1):
        ridge_beam = number == 0
        direction = main + (rng.uniform(-9, 9) if ridge_beam else 90 + rng.uniform(-34, 34))
        half = Vector(((right - left) if look.ridge_horizontal == ridge_beam else (bottom - top)) * rng.uniform(0.20, 0.38), 0).rotate(direction)
        centre = Vector((left + right) / 2, (top + bottom) / 2) if ridge_beam else inside(0.35)
        ends = [Vector(min(max(p.x, left), right), min(max(p.y, top), bottom)) for p in (centre - half, centre + half)]
        thick_line(canvas, (*SOOT, 255), ends[0] + Vector(0.03, 0.04) * unit, ends[1] + Vector(0.03, 0.04) * unit, 0.09 * unit)
        _paint_limbs(canvas, [(ends[0], ends[1], 0.062 * unit)], rng.uniform(0.95, 1.25))


def _broken_walls(canvas, look: HouseLook, box, rng: random.Random) -> None:
    """Remains of the four outer walls, broken off at different heights."""
    unit = WORLD_CELL_PX * SS
    left, top, right, bottom = box
    thickness = 0.10 * unit
    corners = Vector(left, top), Vector(right, top), Vector(right, bottom), Vector(left, bottom)
    for side in range(4):
        start, end = corners[side], corners[(side + 1) % 4]
        inward = (corners[(side + 2) % 4] - end).normalize()
        count = max(3, round((end - start).length() / (0.27 * unit)))
        for i in range(count):
            at_corner = i in (0, count - 1)
            if rng.random() > (0.95 if at_corner else 0.66):
                continue  # this piece of wall is gone
            a, b = start.lerp(end, i / count), start.lerp(end, (i + rng.uniform(0.75, 1.0)) / count)
            color = lerp_color(look.wall, SOOT, rng.uniform(0.30, 0.68))
            depth = inward * thickness * rng.uniform(0.85, 1.15)
            shadow = Vector(0.06, 0.07) * unit
            pygame.draw.polygon(canvas, (34, 30, 29), [a + shadow, b + shadow, b + depth + shadow, a + depth + shadow])
            if side == 2:  # the front wall is seen from outside, like on the intact house
                up = Vector(0, -rng.uniform(0.10, 0.30 if at_corner else 0.22) * unit)
                pygame.draw.polygon(canvas, shade(color, 0.72), [a, b, b + up * rng.uniform(0.6, 1.0), a + up])
                a, b, depth = a + up, b + up, depth * 0.6
            pygame.draw.polygon(canvas, color, [a, b, b + depth, a + depth])
            pygame.draw.line(canvas, shade(color, 1.28), a, b, SS)
