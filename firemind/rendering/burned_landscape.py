"""Turns the painted map into a burned landscape, step by step and only where the fire was.

The healthy map is one large cached image. When cells change, the blocks of 5 x 5 cells around
them are painted again from their parts: ground, scorched ground, debris, then trees, bushes,
rocks and houses in the usual order. Whole objects are exchanged, never parts of them, so a healthy
crown next to the fire stays complete. A burned map costs nothing extra per frame: it simply IS the map.

This class only reads the simulation. All variation comes from the map seed and the position of
the object, so the same map always burns down to the same picture.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX, WORLD_CELL_PX
from firemind.rendering import burned_ground as ground_painter
from firemind.rendering.burned_sprites import burned_sprites, lying_shadow, paint_damaged_house, paint_ruin, withered_library
from firemind.rendering.sprites import SpriteLibrary, soft_shadow
from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.utils.noise import fractal_noise, smoothstep, upsample_weights
from firemind.world.terrain import Terrain
from firemind.world.world_map import Prop, Species, WorldMap

PX = WORLD_CELL_PX
BLOCK = 5              # cells per side of a block; every map size is a multiple of it
MASK_SAMPLES = 8       # resolution of the border between burned and healthy ground, per cell
MANY_BLOCKS = 60       # one block is painted per frame, two if more visible blocks than this are waiting
BLOCKS_WHEN_PAUSED = 16  # nothing else is moving, so a single step can be shown almost at once

# Visual stages of a cell. Each one shows more destruction than the one before.
HEALTHY, IGNITED, BROWNED, BLACKENED, COLLAPSING, GLOWING_REMAINS, BURNED = range(7)
SCORCHED = np.array((0.0, 0.10, 0.36, 0.66, 0.88, 0.96, 1.0), dtype=np.float32)  # share of burned ground


def cell_random(seed: int, x, y, number: int) -> np.ndarray:
    """Repeatable random values 0..1 that depend only on the map seed, a position and a number."""
    value = np.uint64((seed * 1_000_003 + number * 7919) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):  # overflow is intended: it mixes the bits
        for part in (x, y):
            value = value ^ np.round(np.asarray(part, dtype=np.float64) * 1024).astype(np.int64).astype(np.uint64)
            value = value * np.uint64(0x9E3779B97F4A7C15)
            value = value ^ (value >> np.uint64(29))
            value = value * np.uint64(0xBF58476D1CE4E5B9)
            value = value ^ (value >> np.uint64(32))
    return (value >> np.uint64(11)).astype(np.float64) / 2**53


def visual_stages(simulation: FireSimulation) -> np.ndarray:
    """Translate fire states and their age into the visual stages above."""
    state, ticks, p = simulation.state, simulation.ticks_in_state, simulation.parameters
    return np.select(
        [state == FireState.IGNITING, state == FireState.BURNING, state == FireState.SMOLDERING, state == FireState.BURNED],
        [IGNITED, BROWNED + (2 * ticks >= p.burning_ticks), COLLAPSING + (2 * ticks >= p.smoldering_ticks), BURNED],
        HEALTHY).astype(np.uint8)


@dataclass(slots=True, eq=False)
class SceneObject:
    """A tree, bush, rock or house in the painted map. x and y are its centre in cells."""
    image: pygame.Surface
    x: float
    y: float
    kind: str                             # "tree", "bush", "rock" or "house"
    prop: Prop | None = None              # not for houses
    house: int = -1                       # index of the house, -1 for everything else
    burned: pygame.Surface | None = None  # None: fire does not change it (rocks)

    @property
    def row(self) -> int:
        return int(self.y)

    @property
    def col(self) -> int:
        return int(self.x)

    def place(self, image: pygame.Surface) -> tuple[int, int]:
        return round(self.x * PX - image.get_width() / 2), round(self.y * PX - image.get_height() / 2)


class BurnedLandscape:
    def __init__(self, world: WorldMap, sprites: SpriteLibrary):
        self.world = world
        self._withered = withered_library(sprites)
        self._flammable = ~np.isin(world.terrain, (Terrain.WATER, Terrain.ROCK, Terrain.ROAD, Terrain.BRIDGE,
                                                   Terrain.BUILDING))
        self._shape = world.rows // BLOCK, world.cols // BLOCK
        self._stage = np.zeros(world.terrain.shape, dtype=np.uint8)
        self._scorched = np.zeros(world.terrain.shape, dtype=np.float32)
        self._status = [HouseStatus.INTACT] * len(world.houses)
        self._waiting: list[tuple[int, int]] = []       # blocks to be painted, oldest first
        self._touched = np.zeros(self._shape, dtype=bool)  # blocks that differ from the healthy map
        self._simulation: FireSimulation | None = None
        self._version = -1
        self.revision = np.zeros(self._shape, dtype=np.int32)  # counts how often a block was painted

    # --- Preparation (during the loading screen) -----------------------------------------
    def prepare_ground(self, fields: dict[str, np.ndarray], objects: list[SceneObject]) -> Iterator[None]:
        """Paint the scorched ground of the whole map with the shadows of the burned objects.

        `fields` comes from paint_ground(), plus "clean" (healthy ground before shadows were
        added) and "plant_shadows" (their strength).
        """
        world, cell = self.world, GROUND_CELL_PX
        opacity = self._opacity = ground_painter.scorchable(world, fields)
        self._choose_burned_images(objects)
        yield  # let the window react between the slow steps
        colors = yield from ground_painter.paint_scorched_colors(world, fields)
        colors, total = ground_painter.remove_old_shadows(world, colors, opacity, fields["clean"], fields["plant_shadows"])
        yield
        ground = pygame.surfarray.make_surface(np.clip(colors, 0, 255).astype(np.uint8).swapaxes(0, 1))

        cache: dict[int, pygame.Surface] = {}

        def shadow(image: pygame.Surface, alpha: int) -> pygame.Surface:
            if id(image) not in cache:
                size = max(1, image.get_width() * cell // PX), max(1, image.get_height() * cell // PX)
                cache[id(image)] = soft_shadow(pygame.transform.smoothscale(image, size), alpha, 2)
            return cache[id(image)]

        standing = {id(image): lying_shadow(image, size)
                    for (_, size), images in burned_sprites().snags.items() for image in images}
        shadows = []
        for item in objects:
            if item.burned:
                image, dx, dy = standing.get(id(item.burned), (item.burned, 0.07, 0.07))
                shadows.append((shadow(image, 175), item.x + dx, item.y + dy))
        shadows += [(shadow(o.image, 125), o.x + 0.10, o.y + 0.10) for o in objects if o.house < 0 and not o.burned]
        shadows += [(shadow(image, 165), x + 0.05, y + 0.05) for image, x, y in self._logs]
        ground_painter.cast_shadows(ground, shadows)
        # Around ruins the long shadow of the house is gone, around standing houses it is not.
        self._ruin_grounds = []
        for house in world.houses:
            patch = ground_painter.ruin_ground(house, ground, opacity, fields["fine"])
            left, top = ground_painter.ruin_ground_position(house)
            self._ruin_grounds.append((pygame.transform.scale_by(patch, PX // cell), round(left * PX), round(top * PX)))
        ground_painter.cast_shadows(ground, [(shadow(o.image, 135), o.x + offset, o.y + offset)
                                             for o in objects if o.house >= 0 for offset in (0.12, 0.26, 0.40)])
        burned = ground_painter.attach_opacity(ground, total)
        # One more pixel on the right and at the bottom, so that enlarged blocks fit together exactly.
        self._burned_ground = pygame.Surface((burned.get_width() + 1, burned.get_height() + 1), pygame.SRCALPHA)
        for shift in ((1, 1), (1, 0), (0, 1), (0, 0)):
            self._burned_ground.fill((0, 0, 0, 0), burned.get_rect(topleft=shift))
            self._burned_ground.blit(burned, shift)
        self._small_patch = pygame.Surface((BLOCK * cell + 1, BLOCK * cell + 1), pygame.SRCALPHA)
        self._large_patch = pygame.Surface((BLOCK * PX, BLOCK * PX), pygame.SRCALPHA)

    def _choose_burned_images(self, objects: list[SceneObject]) -> None:
        """Decide what every plant and house will look like after the fire."""
        world, sprites, seed = self.world, burned_sprites(), self.world.seed
        self._logs: list[tuple[pygame.Surface, float, float]] = []  # fallen trunks lie flat on the ground
        x, y = np.array([o.x for o in objects] or [0.0]), np.array([o.y for o in objects] or [0.0])
        fate, choice, turn = (cell_random(seed, x, y, number).tolist() for number in range(3))
        for i, item in enumerate(objects):
            if item.kind == "tree":
                dense = world.terrain[item.row, item.col] == Terrain.DENSE_FOREST
                variants = sprites.snags[item.prop.kind >= Species.PINE, item.prop.size]
                item.burned = variants[int(choice[i] * len(variants))]
                if fate[i] < (0.20 if dense else 0.13):  # this tree has fallen: a stump and a trunk beside it
                    angle = turn[i] * 2 * np.pi
                    log = sprites.logs[int(turn[i] * 2 * len(sprites.logs)) % len(sprites.logs)]
                    x, y = item.x + 0.42 * float(np.cos(angle)), item.y + 0.42 * float(np.sin(angle))
                    if self._has_room(log, x, y):
                        item.burned = sprites.stumps[int(choice[i] * len(sprites.stumps))]
                        self._logs.append((log, x, y))
            elif item.kind == "bush":
                variants = sprites.bushes[item.prop.size]
                item.burned = variants[int(choice[i] * len(variants))]

    def _has_room(self, log: pygame.Surface, x: float, y: float) -> bool:
        """A fallen trunk must not reach onto a road, a bridge or into the water."""
        cell = GROUND_CELL_PX
        left, top = round((x - log.get_width() / 2 / PX) * cell), round((y - log.get_height() / 2 / PX) * cell)
        area = pygame.Rect(left, top, log.get_width() * cell // PX + 1, log.get_height() * cell // PX + 1)
        height, width = self._opacity.shape
        if not pygame.Rect(0, 0, width, height).contains(area):
            return False
        return bool(self._opacity[area.top:area.bottom, area.left:area.right].min() > 0.5)

    def prepare_objects(self, base: pygame.Surface, levels: dict[int, pygame.Surface], objects: list[SceneObject]) -> None:
        """`base` is the healthy map without objects, `levels` holds the finished map in several sizes."""
        world = self.world
        self._base = base
        self._original = levels
        self.levels = {cell: image.copy() for cell, image in levels.items()}  # these copies will burn
        self._stale = {cell: np.zeros(self._shape, dtype=bool) for cell in levels if cell != PX}
        self._houses = [{HouseStatus.INTACT: None,
                         HouseStatus.DAMAGED: paint_damaged_house(house, (world.seed, house.col, house.row)),
                         HouseStatus.DESTROYED: paint_ruin(house, (world.seed, house.col, house.row))}
                        for house in world.houses]
        self._debris = self._scatter_debris()
        # Which objects and which debris reach into which block? The order is kept.
        self._objects_in = self._sort_into_blocks(objects, lambda o: (o.x, o.y, max(
            *o.image.get_size(), *(o.burned.get_size() if o.burned else ())) / 2 / PX))
        self._debris_in = self._sort_into_blocks(self._debris, lambda d: (
            (d[1] + d[0].get_width() / 2) / PX, (d[2] + d[0].get_height() / 2) / PX, max(d[0].get_size()) / 2 / PX))
        self._ragged = fractal_noise(world.rows * MASK_SAMPLES + 1, world.cols * MASK_SAMPLES + 1, 0.9 * MASK_SAMPLES, 3,
                                     np.random.default_rng((world.seed, 9)))
        self._row_weights = _with_last_row(upsample_weights(world.rows, world.rows * MASK_SAMPLES))
        self._col_weights = _with_last_row(upsample_weights(world.cols, world.cols * MASK_SAMPLES))

    def _sort_into_blocks(self, things: list, measure) -> dict[tuple[int, int], list]:
        found: dict[tuple[int, int], list] = {}
        for thing in things:
            x, y, reach = measure(thing)
            for row in range(max(0, int((y - reach) // BLOCK)), min(self._shape[0] - 1, int((y + reach) // BLOCK)) + 1):
                for col in range(max(0, int((x - reach) // BLOCK)), min(self._shape[1] - 1, int((x + reach) // BLOCK)) + 1):
                    found.setdefault((row, col), []).append(thing)
        return found

    def _scatter_debris(self) -> list[tuple[pygame.Surface, int, int, int, int]]:
        """Ash, charcoal, twigs, stalks and logs on the ground: (image, left, top, row, col)."""
        sprites, seed = burned_sprites(), self.world.seed
        # Average number per cell: ash, crumbs, twigs, stalks, additional logs.
        amounts = {Terrain.DENSE_FOREST: (0.9, 2.0, 3.0, 0.0, 0.12), Terrain.SPARSE_FOREST: (0.5, 1.4, 2.2, 1.6, 0.05),
                   Terrain.BUSH: (0.5, 1.4, 1.2, 3.0, 0.0), Terrain.GRASS: (0.22, 0.9, 0.4, 5.0, 0.0)}
        debris, logs = [], []
        for number, images in enumerate((sprites.ash, sprites.chunks, sprites.twigs, sprites.tufts, sprites.logs)):
            for terrain, wanted in amounts.items():
                rows, cols = np.nonzero(self.world.terrain == terrain)
                for copy in range(int(np.ceil(wanted[number]))):
                    salt = 100 + 40 * number + 5 * copy
                    chance, dx, dy, which = (cell_random(seed, cols, rows, salt + k) for k in range(4))
                    keep = chance < wanted[number] - copy
                    x, y = cols + dx, rows + dy
                    # Nothing lies on roads, sand, footpaths or bridges.
                    free = self._opacity[(y * GROUND_CELL_PX).astype(int), (x * GROUND_CELL_PX).astype(int)] > 0.85
                    for i in np.flatnonzero(keep & free):
                        entry = images[int(which[i] * len(images))], float(x[i]), float(y[i])
                        if images is not sprites.logs:
                            debris.append(entry)
                        elif self._has_room(*entry):
                            logs.append(entry)
        rows, cols = self.world.terrain.shape
        return [(image, round(x * PX - image.get_width() / 2), round(y * PX - image.get_height() / 2),
                 min(max(int(y), 0), rows - 1), min(max(int(x), 0), cols - 1)) for image, x, y in debris + logs + self._logs]

    # --- Following the fire ----------------------------------------------------------------
    def update(self, simulation: FireSimulation, visible: pygame.Rect, paused: bool) -> tuple[list[pygame.Rect], bool]:
        """Paint some waiting blocks. Returns the changed areas (in cells) and True after a reset."""
        reset = False
        if simulation is not self._simulation or simulation.version != self._version:
            reset = self._follow(simulation)
        if not self._waiting:
            return [], reset
        # What the user can see comes first. The rest is painted one by one, oldest first.
        seen = [block for block in self._waiting if visible.colliderect(_block_area(block))]
        blocks = (seen or self._waiting)[:2 if len(seen) > MANY_BLOCKS else 1]
        if paused:
            blocks = (seen + [block for block in self._waiting if block not in seen])[:BLOCKS_WHEN_PAUSED]
        self._waiting = [block for block in self._waiting if block not in blocks]
        for block in blocks:
            self._paint(block)
        return [_block_area(block) for block in blocks], reset

    def _follow(self, simulation: FireSimulation) -> bool:
        """Find out which blocks have changed since the last look at the simulation."""
        stage = visual_stages(simulation)
        status = [simulation.damage.status(i) for i in range(len(self.world.houses))]
        self._version = simulation.version
        reset = (stage < self._stage).any() or any(new < old for new, old in zip(status, self._status))
        if simulation is not self._simulation:
            reset = reset or bool(self._touched.any())
            self._simulation = simulation
        if reset:
            self._restore()  # burned land never recovers by itself, so this is a reset
        scorched = self._spread_to_edges(SCORCHED[stage])
        changed = _grown((stage != self._stage) | (scorched != self._scorched), 1)
        for i, house in enumerate(self.world.houses):
            if status[i] != self._status[i]:
                changed[max(0, house.row - 1):house.row + house.rows + 1, max(0, house.col - 1):house.col + house.cols + 1] = True
        self._stage, self._scorched, self._status = stage, scorched, status
        blocks = changed.reshape(self._shape[0], BLOCK, self._shape[1], BLOCK).any(axis=(1, 3))
        waiting = set(self._waiting)
        self._waiting += [block for block in zip(*(index.tolist() for index in np.nonzero(blocks))) if block not in waiting]
        return reset

    def _spread_to_edges(self, scorched: np.ndarray) -> np.ndarray:
        """Cells that cannot burn (river bank, roadside) take over the average of their neighbours.

        The true border of the burned ground is then drawn by the shape of the river or road itself
        and not by the square cells.
        """
        known = self._flammable.astype(np.float32)
        total, count = _neighbour_sum(scorched * known), _neighbour_sum(known)
        return np.where(self._flammable, scorched, total / np.maximum(count, 1))

    def _restore(self) -> None:
        """Bring back the healthy map from the untouched originals."""
        for block in zip(*(index.tolist() for index in np.nonzero(self._touched))):
            self.revision[block] += 1
            for cell, image in self.levels.items():
                area = _block_area(block)
                place = pygame.Rect(area.left * cell, area.top * cell, area.width * cell, area.height * cell)
                image.blit(self._original[cell], place, place)
        for stale in self._stale.values():
            stale[:] = False
        self._touched[:] = False
        self._waiting.clear()
        self._stage[:] = HEALTHY
        self._scorched = np.zeros_like(self._scorched)
        self._status = [HouseStatus.INTACT] * len(self._status)

    # --- Painting ----------------------------------------------------------------------------
    def _paint(self, block: tuple[int, int]) -> None:
        cells = _block_area(block)
        area = pygame.Rect(cells.left * PX, cells.top * PX, cells.width * PX, cells.height * PX)
        target = self.levels[PX].subsurface(area)
        target.blit(self._base, (0, 0), area)
        self._paint_scorched_ground(target, cells)
        for i, (image, left, top) in enumerate(self._ruin_grounds):
            if self._status[i] == HouseStatus.DESTROYED:
                target.blit(image, (left - area.left, top - area.top))

        stage = self._stage[max(0, cells.top - 1):cells.bottom + 1, max(0, cells.left - 1):cells.right + 1]
        blits = []
        if (stage >= COLLAPSING).any():
            blits += [(image, (left - area.left, top - area.top))
                      for image, left, top, row, col in self._debris_in.get(block, ()) if self._stage[row, col] >= COLLAPSING]
        for item in self._objects_in.get(block, ()):
            blits += [(image, (left - area.left, top - area.top)) for image, (left, top) in self._pictures(item)]
        target.blits(blits, False)
        self._touched[block] = True
        self.revision[block] += 1
        for stale in self._stale.values():
            stale[block] = True

    def _pictures(self, item: SceneObject) -> list[tuple[pygame.Surface, tuple[int, int]]]:
        """The images that show an object in its present condition."""
        if item.house >= 0:
            image = self._houses[item.house][self._status[item.house]] or item.image
            return [(image, item.place(image))]
        stage = self._stage[item.row, item.col] if item.burned else HEALTHY
        if stage == HEALTHY:
            return [(item.image, item.place(item.image))]
        crown = self._withered.get((id(item.image), int(stage)))
        if stage < COLLAPSING:
            return [(crown, item.place(crown))]
        remains = [(item.burned, item.place(item.burned))]
        return remains if stage == BURNED else remains + [(crown, item.place(crown))]

    def _paint_scorched_ground(self, target: pygame.Surface, cells: pygame.Rect) -> None:
        near = np.s_[max(0, cells.top - 3):cells.bottom + 3], np.s_[max(0, cells.left - 3):cells.right + 3]
        scorched = self._scorched[near]
        if not scorched.any():
            return
        # Everything happens in the coarse resolution of the ground; the result is enlarged once.
        # The two work images are reused, because creating large images again and again is slow.
        cell, small, large = GROUND_CELL_PX, self._small_patch, self._large_patch
        part = pygame.Rect(cells.left * cell, cells.top * cell, *small.get_size())
        small.fill((0, 0, 0, 0))
        small.blit(self._burned_ground, (0, 0), part, special_flags=pygame.BLEND_RGBA_ADD)  # an exact copy
        if scorched.min() < 1:
            small.blit(self._border_mask(cells, near), (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        pygame.transform.smoothscale(small, large.get_size(), large)
        target.blit(large, (0, 0))

    def _border_mask(self, cells: pygame.Rect, near: tuple[slice, slice]) -> pygame.Surface:
        """White image whose opacity says how much of the ground is scorched."""
        lines = np.s_[cells.top * MASK_SAMPLES:cells.bottom * MASK_SAMPLES + 1]
        columns = np.s_[cells.left * MASK_SAMPLES:cells.right * MASK_SAMPLES + 1]
        amount = self._row_weights[lines, near[0]] @ self._scorched[near] @ self._col_weights[columns, near[1]].T
        # Noise frays the border, and half burned ground becomes patchy instead of evenly gray.
        amount = amount * 1.35 + (self._ragged[lines, columns] - 0.5) * 1.5 * np.clip(4 * amount * (1 - amount), 0, 1)
        opacity = np.rint(smoothstep(0.06, 0.94, amount) * 255).astype(np.uint32)
        pixels = (opacity << 24 | 0xFFFFFF).astype("<u4")
        mask = pygame.image.frombuffer(pixels.tobytes(), pixels.shape[::-1], "RGBA")
        return pygame.transform.smoothscale(mask, self._small_patch.get_size())

    # --- Smaller copies of the map --------------------------------------------------------------
    def bring_up_to_date(self, cell: int, area: pygame.Rect | None = None, limit: int | None = None) -> None:
        """Copy newly painted blocks into the map image with `cell` pixels per cell, inside `area` if given."""
        if cell == PX:
            return
        stale = self._stale[cell]
        blocks = [block for block in zip(*(index.tolist() for index in np.nonzero(stale)))
                  if area is None or area.colliderect(_block_area(block))]
        for block in blocks[:limit]:
            cells = _block_area(block)
            source, target = (self.levels[size].subsurface((cells.left * size, cells.top * size, cells.width * size,
                                                            cells.height * size)) for size in (PX, cell))
            pygame.transform.smoothscale(source, target.get_size(), target)
            stale[block] = False

    def catch_up(self) -> None:
        """In quiet frames: prepare one block for another zoom level, so that zooming finds little left to do."""
        for cell, stale in self._stale.items():
            if stale.any():
                self.bring_up_to_date(cell, limit=1)
                return

    def revision_at(self, col: int, row: int) -> int:
        """Changes whenever the picture around a cell has been painted again."""
        near = self.revision[max(0, row - 2) // BLOCK:(row + 2) // BLOCK + 1, max(0, col - 2) // BLOCK:(col + 2) // BLOCK + 1]
        return int(near.sum())


def _block_area(block: tuple[int, int]) -> pygame.Rect:
    return pygame.Rect(block[1] * BLOCK, block[0] * BLOCK, BLOCK, BLOCK)


def _with_last_row(weights: np.ndarray) -> np.ndarray:
    """Repeat the last sample: the masks of the blocks at the map border need one more."""
    return np.concatenate((weights, weights[-1:]))


def _neighbour_sum(values: np.ndarray) -> np.ndarray:
    """Sum over each cell and its eight neighbours."""
    padded = np.pad(values, 1)
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]


def _grown(cells: np.ndarray, distance: int) -> np.ndarray:
    for _ in range(distance):
        cells = _neighbour_sum(cells.astype(np.float32)) > 0
    return cells


# --- Partial scaling -------------------------------------------------------------------------------

def _aligned_span(first: float, last: float, source_size: int, target_size: int) -> tuple[int, int, int, int]:
    """Choose pixels (source start, source end, target start, target end) that cover first..last of the source.

    A part scaled on its own only matches the complete scaled image if it starts and ends at places
    where both have a pixel border. The best places up to 24 pixels further out are used.
    """
    enlarging = int(target_size > source_size)  # pygame maps the first to the last pixel when enlarging
    ratio = (source_size - enlarging) / target_size

    def best(places) -> int:
        return min((p for p in places if 0 <= p <= target_size), key=lambda p: round(abs(p * ratio - round(p * ratio)), 4))

    low, high = int(first / ratio) - 2, int(last / ratio) + 3
    start = best(range(max(0, low), max(0, low) - 25, -1))
    end = best(range(min(target_size, high), min(target_size, high) + 25))
    return round(start * ratio), round(end * ratio) + enlarging, start, end


def rescale_part(source: pygame.Surface, target: pygame.Surface, part: pygame.Rect) -> None:
    """Renew one part (in source pixels) of `target`, which is a smoothly scaled copy of `source`."""
    part = part.clip(source.get_rect())
    if not part:
        return
    left, right, x0, x1 = _aligned_span(part.left, part.right, source.get_width(), target.get_width())
    top, bottom, y0, y1 = _aligned_span(part.top, part.bottom, source.get_height(), target.get_height())
    place = target.subsurface((x0, y0, x1 - x0, y1 - y0))
    pygame.transform.smoothscale(source.subsurface((left, top, right - left, bottom - top)), place.get_size(), place)
