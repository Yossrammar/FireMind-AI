"""Turns the painted map into a burned landscape, step by step and only where the fire was.

The healthy map is one large cached image. When cells change, the blocks of 5 x 5 cells around
them are painted again from their parts: ground, scorched ground, debris, then trees, bushes,
rocks and houses in the usual order. Whole objects are exchanged, never parts of them, so a healthy
crown next to the fire stays complete. A burned map costs nothing extra per frame: it simply IS the map.

When the map has been edited, the scorched version of the blocks around the edited cells is prepared
again: as soon as the fire needs it, otherwise block by block in quiet frames. Firebreaks may be built while the
fire is burning; then the blocks that have already changed are painted again as well.

This class only reads the simulation. All variation comes from the map seed and the position of
the object, so the same map always burns down to the same picture.
"""

from collections.abc import Generator, Iterable, Iterator

import numpy as np
import pygame

from firemind.config import GROUND_CELL_PX, WORLD_CELL_PX
from firemind.rendering import burned_ground as ground_painter
from firemind.rendering.burned_sprites import burned_sprites, lying_shadow, paint_damaged_house, paint_ruin, withered_library
from firemind.rendering.map_painter import MapPainter, SceneObject, finish, pixels, shadow_layer, window
from firemind.rendering.palettes import PALETTES
from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import NON_FLAMMABLE_TERRAIN, FireState
from firemind.utils.noise import fractal_noise, smoothstep, upsample_weights
from firemind.world.terrain import Terrain
from firemind.world.world_map import House, Species

PX = WORLD_CELL_PX
BLOCK = 5              # cells per side of a block; every map size is a multiple of it
MASK_SAMPLES = 8       # resolution of the border between burned and healthy ground, per cell
MANY_BLOCKS = 60       # one block is painted per frame, two if more visible blocks than this are waiting
BURNED_REACH = 3       # so far around an edited cell the burned picture changes (shadows of dead trees, logs)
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
    state, ticks, smoldering = simulation.state, simulation.ticks_in_state, simulation.parameters.smoldering_ticks
    return np.select(
        [state == FireState.IGNITING, state == FireState.BURNING, state == FireState.SMOLDERING, state == FireState.BURNED],
        [IGNITED, BROWNED + (2 * ticks >= simulation.burning_ticks), COLLAPSING + (2 * ticks >= smoldering), BURNED],
        HEALTHY).astype(np.uint8)


class BurnedLandscape:
    def __init__(self, painter: MapPainter):
        self.painter = painter
        self.world = world = painter.world  # terrain and houses come from the painter, because they can be edited
        self._withered = withered_library(painter.sprites)
        self._flammable = ~np.isin(world.terrain, NON_FLAMMABLE_TERRAIN)
        self._shape = world.rows // BLOCK, world.cols // BLOCK
        self._stage = np.zeros(world.terrain.shape, dtype=np.uint8)
        self._scorched = np.zeros(world.terrain.shape, dtype=np.float32)
        self._house_list = world.houses  # confirmed houses, in the order of the simulation
        self._status = [HouseStatus.INTACT] * len(world.houses)
        self._waiting: list[tuple[int, int]] = []       # blocks to be painted, oldest first
        self._touched = np.zeros(self._shape, dtype=bool)  # blocks that differ from the healthy map
        self._outdated = np.zeros(self._shape, dtype=bool)  # blocks whose burned version must be prepared again
        self._borders_outdated = np.zeros(self._shape, dtype=bool)  # blocks in which other ground can burn now
        self._preparation: Iterator[None] | None = None  # unfinished work on one of them
        self.is_edited = False                           # True while the picture shows unconfirmed edits
        self._simulation: FireSimulation | None = None
        self._version = -1
        self.revision = np.zeros(self._shape, dtype=np.int32)  # counts how often a block was painted

    # --- Preparation (during the loading screen) -----------------------------------------
    def prepare_ground(self, fields: dict[str, np.ndarray]) -> Iterator[None]:
        """Paint the scorched ground of the whole map with the shadows of the burned objects.

        `fields` comes from MapPainter.paint().
        """
        painter, whole = self.painter, self.painter.whole
        ground_area = painter.ground_area(whole)
        self._bridge_distances = ground_painter.bridge_distances(self.world)
        self._opacity = ground_painter.scorchable(fields, self._away_from_bridges(ground_area))
        self._standing = {id(image): lying_shadow(image, size)
                          for (_, size), images in burned_sprites().snags.items() for image in images}
        self._choose_burned_images(painter.objects_near(whole))
        yield  # let the window react between the slow steps
        ground, total = yield from self._paint_burned_ground(fields, whole)
        self._ruin_grounds = {house: self._paint_ruin_ground(house, ground, (0, 0), fields["fine"])
                              for house in self._house_list}
        self._outdated_ruins: set[House] = set()
        self._add_house_shadows(ground, (0, 0))
        # One more pixel on the right and at the bottom, so that enlarged blocks fit together exactly.
        self._burned_ground = pygame.Surface((ground.get_width() + 1, ground.get_height() + 1), pygame.SRCALPHA)
        self._store_burned_ground(ground_painter.attach_opacity(ground, total), (0, 0))
        cell = GROUND_CELL_PX
        self._small_patch = pygame.Surface((BLOCK * cell + 1, BLOCK * cell + 1), pygame.SRCALPHA)
        self._large_patch = pygame.Surface((BLOCK * PX, BLOCK * PX), pygame.SRCALPHA)

    def _away_from_bridges(self, area: pygame.Rect) -> np.ndarray:
        return ground_painter.away_from_bridges(self._bridge_distances, self.painter.ground.shape, window(area))

    def _paint_burned_ground(self, fields: dict[str, np.ndarray], cells: pygame.Rect
                             ) -> Generator[None, None, tuple[pygame.Surface, np.ndarray]]:
        """Scorched ground of some cells without house shadows, and its opacity. `fields` belongs to these cells."""
        painter, area = self.painter, self.painter.ground_area(cells)
        part = window(area)
        colors = yield from ground_painter.paint_scorched_colors(
            painter.terrain, PALETTES[self.world.config.environment], fields, painter.ground.shape, part)
        colors, total = ground_painter.remove_old_shadows(colors, self._opacity[part], self._away_from_bridges(area),
                                                          fields["clean"], fields["plant_shadows"])
        yield
        ground = pygame.surfarray.make_surface(np.clip(colors, 0, 255).astype(np.uint8).swapaxes(0, 1))
        shadows = []
        for item in painter.objects_near(cells, BURNED_REACH):
            if item.burned:
                image, dx, dy = self._standing.get(id(item.burned), (item.burned, 0.07, 0.07))
                shadows.append((painter.shadows.get(image, 175, 2), item.x + dx, item.y + dy))
            elif item.house < 0:
                shadows.append((painter.shadows.get(item.image, 125, 2), item.x + 0.10, item.y + 0.10))
            if item.log:
                image, x, y = item.log
                shadows.append((painter.shadows.get(image, 165, 2), x + 0.05, y + 0.05))
        ground.blit(shadow_layer(ground.get_size(), area.topleft, shadows), (0, 0))
        return ground, total

    def _add_house_shadows(self, ground: pygame.Surface, origin: tuple[int, int]) -> None:
        shadows = [(self.painter.shadows.get(o.image, 135, 2), o.x + offset, o.y + offset)
                   for o in self.painter.houses for offset in (0.12, 0.26, 0.40)]
        ground.blit(shadow_layer(ground.get_size(), origin, shadows), (0, 0))

    def _paint_ruin_ground(self, house: House, ground: pygame.Surface, origin: tuple[int, int], fine: np.ndarray
                           ) -> tuple[pygame.Surface, int, int]:
        """Ash around a ruin (image, left, top). There the long shadow of the house is gone, around standing houses
        it is not; so `ground` must not have house shadows yet. It begins at the pixel `origin`, just like `fine`."""
        place = ground_painter.ruin_area(house, self.painter.ground.shape)
        local = place.move(-origin[0], -origin[1])
        patch = ground_painter.ruin_ground(house, place, ground.subsurface(local), self._opacity[window(place)],
                                           fine[window(local)])
        left, top = ground_painter.ruin_ground_position(house)
        return pygame.transform.scale_by(patch, PX // GROUND_CELL_PX), round(left * PX), round(top * PX)

    def _store_burned_ground(self, burned: pygame.Surface, position: tuple[int, int]) -> None:
        """Copy a part into the large image. At the right and lower end of the map the last pixels are repeated."""
        target, (left, top) = self._burned_ground, position
        at_end = left + burned.get_width() == target.get_width() - 1, top + burned.get_height() == target.get_height() - 1
        for dx, dy in ((1, 1), (1, 0), (0, 1), (0, 0)):
            if (at_end[0] or not dx) and (at_end[1] or not dy):
                target.fill((0, 0, 0, 0), burned.get_rect(topleft=(left + dx, top + dy)))
                target.blit(burned, (left + dx, top + dy))

    def _choose_burned_images(self, objects: list[SceneObject]) -> None:
        """Decide what every plant will look like after the fire."""
        sprites, seed = burned_sprites(), self.world.seed
        x, y = np.array([o.x for o in objects] or [0.0]), np.array([o.y for o in objects] or [0.0])
        fate, choice, turn = (cell_random(seed, x, y, number).tolist() for number in range(3))
        for i, item in enumerate(objects):
            if item.kind == "tree":
                dense = self.painter.terrain[item.row, item.col] == Terrain.DENSE_FOREST
                variants = sprites.snags[item.prop.kind >= Species.PINE, item.prop.size]
                item.burned = variants[int(choice[i] * len(variants))]
                if fate[i] < (0.20 if dense else 0.13):  # this tree has fallen: a stump and a trunk beside it
                    angle = turn[i] * 2 * np.pi
                    log = sprites.logs[int(turn[i] * 2 * len(sprites.logs)) % len(sprites.logs)]
                    x, y = item.x + 0.42 * float(np.cos(angle)), item.y + 0.42 * float(np.sin(angle))
                    if self._has_room(log, x, y):
                        item.burned = sprites.stumps[int(choice[i] * len(sprites.stumps))]
                        item.log = log, x, y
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

    def prepare_objects(self, base: pygame.Surface, levels: dict[int, pygame.Surface]) -> None:
        """`base` is the healthy map without objects, `levels` holds the finished map in several sizes."""
        world = self.world
        self._base = base
        self._original = levels
        self.levels = {cell: image.copy() for cell, image in levels.items()}  # these copies will burn
        self._stale = {cell: np.zeros(self._shape, dtype=bool) for cell in levels if cell != PX}
        self._damaged_houses = {house: self._paint_damaged(house) for house in self._house_list}
        # Which objects and which debris reach into which block? The order is kept.
        objects = self.painter.objects_near(self.painter.whole)
        self._objects_in = self._sort_into_blocks(objects, _object_extent)
        self._debris_in = self._sort_into_blocks(self._scatter_debris(self.painter.whole, objects), _debris_extent)
        self._ragged = fractal_noise(world.rows * MASK_SAMPLES + 1, world.cols * MASK_SAMPLES + 1, 0.9 * MASK_SAMPLES, 3,
                                     np.random.default_rng((world.seed, 9)))
        self._row_weights = _with_last_row(upsample_weights(world.rows, world.rows * MASK_SAMPLES))
        self._col_weights = _with_last_row(upsample_weights(world.cols, world.cols * MASK_SAMPLES))

    def _paint_damaged(self, house: House) -> dict[HouseStatus, pygame.Surface]:
        position = self.world.seed, house.col, house.row
        return {HouseStatus.DAMAGED: paint_damaged_house(house, position), HouseStatus.DESTROYED: paint_ruin(house, position)}

    def _sort_into_blocks(self, things: list, measure) -> dict[tuple[int, int], list]:
        found: dict[tuple[int, int], list] = {}
        for thing in things:
            x, y, reach = measure(thing)
            for row in range(max(0, int((y - reach) // BLOCK)), min(self._shape[0] - 1, int((y + reach) // BLOCK)) + 1):
                for col in range(max(0, int((x - reach) // BLOCK)), min(self._shape[1] - 1, int((x + reach) // BLOCK)) + 1):
                    found.setdefault((row, col), []).append(thing)
        return found

    def _scatter_debris(self, cells: pygame.Rect, objects: list[SceneObject]) -> list[tuple[pygame.Surface, int, int, int, int]]:
        """Ash, charcoal, twigs and stalks in some cells, and the trunks of `objects`: (image, left, top, row, col)."""
        sprites, seed = burned_sprites(), self.world.seed
        # Average number per cell: ash, crumbs, twigs, stalks, additional logs.
        amounts = {Terrain.DENSE_FOREST: (0.9, 2.0, 3.0, 0.0, 0.12), Terrain.SPARSE_FOREST: (0.5, 1.4, 2.2, 1.6, 0.05),
                   Terrain.BUSH: (0.5, 1.4, 1.2, 3.0, 0.0), Terrain.GRASS: (0.22, 0.9, 0.4, 5.0, 0.0)}
        debris, logs = [], []
        for number, images in enumerate((sprites.ash, sprites.chunks, sprites.twigs, sprites.tufts, sprites.logs)):
            for terrain, wanted in amounts.items():
                rows, cols = np.nonzero(self.painter.terrain[window(cells)] == terrain)
                rows, cols = rows + cells.top, cols + cells.left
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
        rows, cols = self.painter.terrain.shape
        return [(image, round(x * PX - image.get_width() / 2), round(y * PX - image.get_height() / 2),
                 min(max(int(y), 0), rows - 1), min(max(int(x), 0), cols - 1)) for image, x, y in debris + logs + [item.log for item in objects if item.log]]

    # --- Editing the map ----------------------------------------------------------------------
    def show_edit(self, cells: pygame.Rect, image: pygame.Surface) -> None:
        """Show a new healthy picture of some cells. restore() takes it back, keep_edits() makes it permanent."""
        self.levels[PX].blit(image, pixels(cells, PX))
        blocks = _blocks_of(cells)
        self._touched[blocks] = True
        self.revision[blocks] += 1
        for stale in self._stale.values():
            stale[blocks] = True

    def show_change(self, cells: pygame.Rect, image: pygame.Surface) -> None:
        """Like show_edit(), but the change is final at once, also during a fire: a firebreak.

        Blocks that the fire has changed keep their picture for now; note_changes() lets them be painted again.
        """
        self._original[PX].blit(image, pixels(cells, PX))
        chosen = np.zeros(self._shape, dtype=bool)
        chosen[_blocks_of(cells)] = True
        for block in _blocks(chosen):
            source = self._original[PX].subsurface(pixels(_block_area(block), PX))
            for cell, original in self._original.items():
                place = pixels(_block_area(block), cell)
                if cell != PX:
                    pygame.transform.smoothscale(source, place.size, original.subsurface(place))
                if not self._touched[block]:
                    self.levels[cell].blit(original, place, place)
                    if cell != PX:
                        self._stale[cell][block] = False
            self.revision[block] += 1

    def show_original(self, cells: np.ndarray, near_edits: np.ndarray) -> list[pygame.Rect]:
        """Copy marked cells back from the healthy map, because the edits around them were erased.

        Blocks without any remaining edit (`near_edits`: cells whose picture may differ) become exactly the
        original again in all sizes. Returns the renewed areas.
        """
        for row, col in np.argwhere(cells).tolist():
            place = pygame.Rect(col * PX, row * PX, PX, PX)
            self.levels[PX].blit(self._original[PX], place, place)
        changed = self._has_any(cells) & self._touched  # other blocks were never painted, they still are the original
        self.revision[changed] += 1
        for stale in self._stale.values():
            stale |= changed
        finished = self._touched & ~self._has_any(near_edits)
        self._restore_blocks(finished)
        return [_block_area(block) for block in _blocks(changed | finished)]

    def _has_any(self, cells: np.ndarray) -> np.ndarray:
        """Blocks that contain at least one marked cell."""
        return cells.reshape(self._shape[0], BLOCK, self._shape[1], BLOCK).any(axis=(1, 3))

    def keep_edits(self, edited: Iterable[tuple[int, int]]) -> None:
        """The edited picture becomes the healthy map that a fire destroys and a reset brings back."""
        for cell in self.levels:
            self.bring_up_to_date(cell)
        for block in _blocks(self._touched):
            for cell, image in self.levels.items():
                place = pixels(_block_area(block), cell)
                self._original[cell].blit(image, place, place)
        self._touched[:] = False
        self.is_edited = False
        self.note_changes(edited)

    def note_changes(self, edited: Iterable[tuple[int, int]]) -> None:
        """These cells now have another content for good: their burned version has to be prepared again."""
        painter, changed = self.painter, np.zeros(self.world.terrain.shape, dtype=bool)
        painter.update_shapes()
        for col, row in edited:
            changed[row, col] = True
        borders = painter.changed_borders
        near = grown(changed, BURNED_REACH) | grown(borders, BURNED_REACH + 1)  # one more: fallen trunks may move
        blocks = self._has_any(near)
        self._outdated |= blocks
        self._borders_outdated |= self._has_any(borders)
        borders[:] = False
        self._preparation = None  # it was begun with the old content
        self._flammable = ~np.isin(painter.terrain, NON_FLAMMABLE_TERRAIN)
        if painter.house_list != self._house_list:
            self._house_list = painter.house_list
            self._status = [HouseStatus.INTACT] * len(self._house_list)
            for known in (self._ruin_grounds, self._damaged_houses):
                for house in known.keys() - set(self._house_list):
                    del known[house]
        self._outdated_ruins = {house for house in self._house_list if house in self._outdated_ruins
                                or house not in self._ruin_grounds or near[house.row:house.row + house.rows,
                                                                           house.col:house.col + house.cols].any()}
        waiting = set(self._waiting)
        self._waiting += [block for block in _blocks(blocks & self._touched) if block not in waiting]

    def begin_edit(self) -> None:
        """From now on the terrain of the painter is not confirmed, so nothing may be prepared from it."""
        self.is_edited = True
        self._preparation = None

    def _continue_preparation(self, block: tuple[int, int]) -> None:
        """One step of preparing a block again after an edit. An earlier begun block is completed first."""
        if self._preparation is None:
            self._preparation = self._prepare_borders() if self._borders_outdated.any() else self._prepare_block(block)
        if next(self._preparation, "finished") == "finished":
            self._preparation = None

    def _prepare_borders(self) -> Iterator[None]:
        """Water, footpaths or firebreaks have changed: find out again where the ground can burn. This comes before
        everything else, because it decides where trunks and debris can lie."""
        painter, size = self.painter, GROUND_CELL_PX
        blocks = _blocks(self._borders_outdated)
        for number, block in enumerate(blocks, start=1):
            place = pixels(_block_area(block), size)
            self._opacity[window(place)] = ground_painter.scorchable(painter.ground.borders(window(place)),
                                                                     self._away_from_bridges(place))
            if number % 4 == 0:
                yield
        again = {id(item): item for block in blocks for item in painter.objects_near(_block_area(block), 1)
                 if item.kind in ("tree", "bush")}
        for item in again.values():
            item.burned = item.log = None
        self._choose_burned_images(list(again.values()))
        self._borders_outdated[:] = False

    def _prepare_block(self, block: tuple[int, int]) -> Iterator[None]:
        """Paint the burned version of a block again, exactly as prepare_ground() does for the whole map.

        Generator: every step is short enough for one frame.
        """
        painter, cells, fields = self.painter, _block_area(block), {}
        near = self._objects_with_burned_images(cells)
        self._base.blit(finish(painter.paint(cells, fields)), pixels(cells, PX))
        yield
        ground, total = finish(self._paint_burned_ground(fields, cells))
        yield
        area, place = painter.ground_area(cells), pixels(cells, GROUND_CELL_PX)
        place = pygame.Rect(place.topleft, (place.width + 1, place.height + 1)).clip(area)  # _paint() needs one more
        self._add_house_shadows(ground, area.topleft)
        burned = ground_painter.attach_opacity(ground, total)
        self._store_burned_ground(burned.subsurface(place.move(-area.left, -area.top)), place.topleft)
        self._objects_in[block] = self._sort_into_blocks(near, _object_extent).get(block, [])
        scattered = self._scatter_debris(cells.inflate(4, 4).clip(painter.whole), near)
        self._debris_in[block] = self._sort_into_blocks(scattered, _debris_extent).get(block, [])
        for house in [house for house in self._house_list if house in self._outdated_ruins]:
            around = pygame.Rect(house.col, house.row, house.cols, house.rows).inflate(2, 2).clip(painter.whole)
            if self._ruin_blocks(house)[block]:  # its ash reaches into this block
                yield
                if house not in self._damaged_houses:
                    self._damaged_houses[house] = self._paint_damaged(house)
                    yield
                self._objects_with_burned_images(around)
                fields = {}
                finish(painter.paint(around, fields))
                yield
                ground, _ = finish(self._paint_burned_ground(fields, around))
                self._ruin_grounds[house] = self._paint_ruin_ground(
                    house, ground, painter.ground_area(around).topleft, fields["fine"])
                self._outdated_ruins.discard(house)
        self._outdated[block] = False

    def _ruin_blocks(self, house: House) -> np.ndarray:
        """Blocks into which the ash around a destroyed house reaches."""
        area = ground_painter.ruin_area(house, self.painter.ground.shape)
        size = BLOCK * GROUND_CELL_PX
        blocks = np.zeros(self._shape, dtype=bool)
        blocks[area.top // size:(area.bottom - 1) // size + 1, area.left // size:(area.right - 1) // size + 1] = True
        return blocks

    def _objects_with_burned_images(self, cells: pygame.Rect) -> list[SceneObject]:
        """Everything that can leave a mark in these cells. New plants still need their burned version."""
        near = self.painter.objects_near(cells, BURNED_REACH + 1)
        self._choose_burned_images([item for item in near if item.kind in ("tree", "bush") and not item.burned])
        return near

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
        for house, status in zip(self._house_list, self._status):  # the ruin of a new house may not be painted yet
            if status == HouseStatus.DESTROYED and house not in self._ruin_grounds:
                self._outdated |= self._ruin_blocks(house)
        outdated = [block for block in blocks if self._outdated[block]]
        if outdated:  # after an edit: these blocks have to wait until their burned version is ready
            self._continue_preparation(outdated[0])
            blocks = [block for block in blocks if not self._outdated[block]]
        self._waiting = [block for block in self._waiting if block not in blocks]
        for block in blocks:
            self._paint(block)
        return [_block_area(block) for block in blocks], reset

    def _follow(self, simulation: FireSimulation) -> bool:
        """Find out which blocks have changed since the last look at the simulation."""
        stage = visual_stages(simulation)
        status = [simulation.damage.status(i) for i in range(len(self._house_list))]
        self._version = simulation.version
        reset = (stage < self._stage).any() or any(new < old for new, old in zip(status, self._status))
        if simulation is not self._simulation:
            reset = reset or bool(self._touched.any() and not self.is_edited)
            self._simulation = simulation
        if reset:
            self.restore()  # burned land never recovers by itself, so this is a reset
        scorched = self._spread_to_edges(SCORCHED[stage])
        changed = grown((stage != self._stage) | (scorched != self._scorched), 1)
        for i, house in enumerate(self._house_list):
            if status[i] != self._status[i]:
                changed[max(0, house.row - 1):house.row + house.rows + 1, max(0, house.col - 1):house.col + house.cols + 1] = True
        self._stage, self._scorched, self._status = stage, scorched, status
        blocks = self._has_any(changed)
        waiting = set(self._waiting)
        self._waiting += [block for block in _blocks(blocks) if block not in waiting]
        return reset

    def _spread_to_edges(self, scorched: np.ndarray) -> np.ndarray:
        """Cells that cannot burn (river bank, roadside) take over the average of their neighbours.

        The true border of the burned ground is then drawn by the shape of the river or road itself
        and not by the square cells.
        """
        known = self._flammable.astype(np.float32)
        total, count = _neighbour_sum(scorched * known), _neighbour_sum(known)
        return np.where(self._flammable, scorched, total / np.maximum(count, 1))

    def restore(self) -> bool:
        """Bring back the healthy map from the untouched originals. Returns False if nothing had changed."""
        changed = bool(self._touched.any())
        self._restore_blocks(self._touched.copy())
        self.is_edited = False
        self._waiting.clear()
        self._stage[:] = HEALTHY
        self._scorched = np.zeros_like(self._scorched)
        self._status = [HouseStatus.INTACT] * len(self._status)
        return changed

    def _restore_blocks(self, blocks: np.ndarray) -> None:
        for block in _blocks(blocks):
            self.revision[block] += 1
            for cell, image in self.levels.items():
                place = pixels(_block_area(block), cell)
                image.blit(self._original[cell], place, place)
        for stale in self._stale.values():
            stale[blocks] = False
        self._touched[blocks] = False

    # --- Painting ----------------------------------------------------------------------------
    def _paint(self, block: tuple[int, int]) -> None:
        cells = _block_area(block)
        area = pixels(cells, PX)
        target = self.levels[PX].subsurface(area)
        target.blit(self._base, (0, 0), area)
        self._paint_scorched_ground(target, cells)
        for house, status in zip(self._house_list, self._status):
            if status == HouseStatus.DESTROYED and self._ruin_blocks(house)[block]:
                image, left, top = self._ruin_grounds[house]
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
            status = self._status[item.house]
            image = item.image if status == HouseStatus.INTACT else self._damaged_houses[self._house_list[item.house]][status]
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
        blocks = [block for block in _blocks(stale)
                  if area is None or area.colliderect(_block_area(block))]
        for block in blocks[:limit]:
            cells = _block_area(block)
            source, target = (self.levels[size].subsurface(pixels(cells, size)) for size in (PX, cell))
            pygame.transform.smoothscale(source, target.get_size(), target)
            stale[block] = False

    def catch_up(self) -> None:
        """In quiet frames: prepare one block for another zoom level or for a fire after an edit, so that zooming
        and burning find little left to do."""
        for cell, stale in self._stale.items():
            if stale.any():
                self.bring_up_to_date(cell, limit=1)
                return
        if self._outdated.any() and not self.is_edited:
            self._continue_preparation(_blocks(self._outdated)[0])

    def revision_at(self, col: int, row: int) -> int:
        """Changes whenever the picture around a cell has been painted again."""
        near = self.revision[max(0, row - 2) // BLOCK:(row + 2) // BLOCK + 1, max(0, col - 2) // BLOCK:(col + 2) // BLOCK + 1]
        return int(near.sum())


def _block_area(block: tuple[int, int]) -> pygame.Rect:
    return pygame.Rect(block[1] * BLOCK, block[0] * BLOCK, BLOCK, BLOCK)


def _blocks_of(cells: pygame.Rect) -> tuple[slice, slice]:
    return np.s_[cells.top // BLOCK:(cells.bottom - 1) // BLOCK + 1, cells.left // BLOCK:(cells.right - 1) // BLOCK + 1]


def _blocks(mask: np.ndarray) -> list[tuple[int, int]]:
    """Positions (row, col) of all marked blocks."""
    return list(zip(*(index.tolist() for index in np.nonzero(mask))))


def _object_extent(item: SceneObject) -> tuple[float, float, float]:
    """Centre and reach of an object in cells, before and after the fire."""
    return item.x, item.y, max(*item.image.get_size(), *(item.burned.get_size() if item.burned else ())) / 2 / PX


def _debris_extent(debris: tuple) -> tuple[float, float, float]:
    image, left, top = debris[:3]
    return (left + image.get_width() / 2) / PX, (top + image.get_height() / 2) / PX, max(image.get_size()) / 2 / PX


def _with_last_row(weights: np.ndarray) -> np.ndarray:
    """Repeat the last sample: the masks of the blocks at the map border need one more."""
    return np.concatenate((weights, weights[-1:]))


def _neighbour_sum(values: np.ndarray) -> np.ndarray:
    """Sum over each cell and its eight neighbours."""
    padded = np.pad(values, 1)
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]


def grown(cells: np.ndarray, distance: int) -> np.ndarray:
    for _ in range(distance):
        cells = _neighbour_sum(cells.astype(np.float32)) > 0
    return cells
