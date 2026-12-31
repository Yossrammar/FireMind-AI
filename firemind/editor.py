"""State of the map editor. Contains no drawing code and does not import pygame.

The editor works on a draft, a copy of the map. The simulation and the original map know
nothing about it, so cancelling simply means forgetting the draft.

The content of a cell depends only on the original map, the terrain painted there and the houses around it, never
on the way there. All tools, the eraser, undo and redo therefore work alike: they say which terrain the cells
and which houses the map shall have, and `_set` does the rest. `changes` holds the content of every cell that
differs from the original; from it, `edited_map` builds the new map when the changes are applied.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from firemind.world.planting import PAINTABLE, create_plants, find_open_land, make_room
from firemind.world.terrain import FOREST_TYPES, TERRAIN_INFO, VEGETATION, Terrain
from firemind.world.world_map import Cell, Content, House, WorldMap, props_by_cell, union_distance, with_contents

BRUSH_SIZES = (1, 3, 5, 7)  # diameter in cells
HOUSE_SIZES = ((2, 2), (3, 2), (2, 3), (3, 3))  # columns x rows, the same sizes as in generated villages
BUILDING_LAND = (*VEGETATION, Terrain.ROCK, Terrain.FIREBREAK)
ROAD_DISTANCE = {"water": 1.0, "house": 0.6}  # from the edge of a road to the centre of the cell
HISTORY = 200  # so many steps can be undone


@dataclass(frozen=True)
class EditorTool:
    label: str
    description: str
    terrain: Terrain | None = None  # None: the eraser, which has no terrain of its own


def _terrain_tool(terrain: Terrain, description: str = "") -> EditorTool:
    return EditorTool(TERRAIN_INFO[terrain].label, description or TERRAIN_INFO[terrain].description, terrain)


HOUSE_TOOL = _terrain_tool(Terrain.BUILDING, "Click free land to build a house. Click a house to remove it.")
ERASER = EditorTool("Eraser", "Restores cells to how they were when you opened the editor.")
EDITOR_TOOLS = (*map(_terrain_tool, (Terrain.DENSE_FOREST, Terrain.SPARSE_FOREST, Terrain.BUSH, Terrain.GRASS)),
                _terrain_tool(Terrain.WATER, "Ponds and rivers with sandy banks. Fire cannot cross water."),
                _terrain_tool(Terrain.ROCK), HOUSE_TOOL, ERASER)


@dataclass
class Step:
    """One operation that can be undone: a complete brush stroke or one house."""
    before: dict[Cell, Terrain] = field(default_factory=dict)
    after: dict[Cell, Terrain] = field(default_factory=dict)
    houses_before: tuple[House, ...] = ()
    houses_after: tuple[House, ...] = ()


class MapEditor:
    def __init__(self, world: WorldMap):
        self.original = world
        # The grids are copied. The tuples of trees, houses ... cannot be changed, only replaced.
        self.draft = replace(world, terrain=world.terrain.copy(), vegetation=world.vegetation.copy(),
                             plantable=world.plantable.copy(), tree_count=world.tree_count.copy())
        self.tool = EDITOR_TOOLS[0]
        self.brush_size = BRUSH_SIZES[0]
        self.house_size = HOUSE_SIZES[1]
        self.changes: dict[Cell, Content] = {}
        self.changed_count = 0  # cells whose terrain or house is not the original one
        self._undo: list[Step] = []
        self._redo: list[Step] = []
        self._stroke: Step | None = None  # the operation in progress
        self._original_props = props_by_cell(world)
        self._open_paths = find_open_land(replace(world, houses=()))  # land far away from roads and rivers
        self._note_houses()
        self._usual_growth = {terrain: _usual_growth(world, terrain) for terrain in VEGETATION}
        y, x = np.mgrid[0:world.rows, 0:world.cols] + 0.5
        self._road_distance = -union_distance(world.roads, x, y)

    # --- Reading ---------------------------------------------------------------------
    @property
    def has_changes(self) -> bool:
        return bool(self.changes) or self.draft.houses != self.original.houses

    @property
    def houses(self) -> tuple[House, ...]:
        return self.draft.houses

    def content(self, cell: Cell) -> Content:
        return self.changes.get(cell) or self.original_content(cell)

    def original_content(self, cell: Cell) -> Content:
        return self.original.terrain_at(*cell), self._original_props.get(cell, ())

    def cells_under_brush(self, col: int, row: int) -> list[Cell]:
        """Cells a click at (col, row) refers to. The brush is cut off at the border of the map."""
        return [(col + dx, row + dy) for dx, dy in brush_shape(self.brush_size) if self.draft.in_bounds(col + dx, row + dy)]

    def change_brush_size(self, step: int) -> None:
        """Next larger (+1) or smaller (-1) brush or house; at the ends nothing happens."""
        name, sizes = ("house_size", HOUSE_SIZES) if self.tool is HOUSE_TOOL else ("brush_size", BRUSH_SIZES)
        index = sizes.index(getattr(self, name)) + step
        setattr(self, name, sizes[min(max(index, 0), len(sizes) - 1)])

    # --- What the tools do -------------------------------------------------------------
    def is_protected(self, cell: Cell) -> bool:
        """Roads, bridges and houses are never painted over. The eraser may take back a new or removed house."""
        return self.draft.terrain_at(*cell) not in PAINTABLE and not (self.tool is ERASER and cell in self._other_houses)

    def problem(self, cell: Cell) -> str | None:
        """Why the tool cannot paint this cell, or None if it can."""
        if self.is_protected(cell):
            return f"{TERRAIN_INFO[self.draft.terrain_at(*cell)].label}: protected, cannot be painted"
        if self.tool.terrain == Terrain.WATER:
            if self._road_distance[cell[1], cell[0]] < ROAD_DISTANCE["water"]:
                return "Too close to a road for water"
            if cell in self._around_houses:
                return "Too close to a house for water"
        return None

    def plan(self, cells: Iterable[Cell]) -> dict[Cell, Terrain]:
        """The new terrain of all cells that the brush would really change.

        Protected cells and cells that already have this terrain are left out. The eraser always restores
        complete houses, so its plan can reach beyond the brush.
        """
        if self.tool is ERASER:
            return {cell: self.original.terrain_at(*cell) for cell in self._to_restore(cells)}
        if self.tool is HOUSE_TOOL:
            return {}
        return {cell: self.tool.terrain for cell in cells
                if self.draft.terrain_at(*cell) != self.tool.terrain and self.problem(cell) is None}

    def paint(self, cells: Iterable[Cell]) -> dict[Cell, Content]:
        """Paint or erase with the chosen tool. Returns the new content of the cells that really have changed."""
        planned = self.plan(cells)
        if not planned:
            return {}
        houses = None
        if self.tool is ERASER:
            kept = {house for house in self.houses if house in self.original.houses or planned.keys().isdisjoint(house.cells())}
            houses = kept | {house for house in self.original.houses if not planned.keys().isdisjoint(house.cells())}
        return self._as_step(planned, houses)

    def _to_restore(self, cells: Iterable[Cell]) -> set[Cell]:
        """Changed cells below the eraser. A house that is touched is restored or removed as a whole."""
        found = {cell for cell in cells if cell in self._other_houses
                 or self.draft.terrain[cell[1], cell[0]] != self.original.terrain[cell[1], cell[0]]}
        different = [set(house.cells()) for house in set(self.houses) ^ set(self.original.houses)]
        grows = True
        while grows:  # a new house may stand where parts of two old ones were
            touched = [house for house in different if house & found and not house <= found]
            found.update(*touched)
            grows = bool(touched)
        return found

    # --- Houses ----------------------------------------------------------------------------
    def house_at(self, cell: Cell) -> House | None:
        return next((house for house in self.houses if house.col <= cell[0] < house.col + house.cols
                     and house.row <= cell[1] < house.row + house.rows), None)

    def planned_house(self, cell: Cell) -> House:
        """The house that a click on this cell would build. Its look depends only on the seed and the place."""
        cols, rows = self.house_size
        col, row = cell[0] - (cols - 1) // 2, cell[1] - (rows - 1) // 2
        style = np.random.default_rng((self.original.seed, 11, col + 9, row + 9)).integers(0, 1000)
        return House(col, row, cols, rows, int(style))

    def house_problem(self, house: House) -> str | None:
        """Why this house cannot be built, or None. The rules are those of the generated villages."""
        world, cells, around = self.draft, house.cells(), house.cells(margin=1)
        if not all(world.in_bounds(*cell) for cell in around):
            return "A house needs one free cell to the border of the map"
        blocked = next((world.terrain_at(*cell) for cell in cells if world.terrain_at(*cell) not in BUILDING_LAND), None)
        if blocked is not None:
            return f"{TERRAIN_INFO[blocked].label}: no house can be built here"
        terrain = {world.terrain_at(*cell) for cell in around}
        if Terrain.BUILDING in terrain:
            return "Too close to another house"
        if Terrain.WATER in terrain:
            return "Too close to the water"
        if min(self._road_distance[row, col] for col, row in cells) < ROAD_DISTANCE["house"]:
            return "Too close to a road"
        return None

    def click_house(self, cell: Cell) -> tuple[dict[Cell, Content], str]:
        """Remove the house in this cell, or else build a new one. Returns the changed cells and a message."""
        house = self.house_at(cell)
        if house:
            # Below a house of the original map there is a meadow, below a new one what stood there before.
            terrain = {c: Terrain.GRASS if self.original.terrain_at(*c) == Terrain.BUILDING else self.original.terrain_at(*c)
                       for c in house.cells()}
            return self._as_step(terrain, set(self.houses) - {house}), "House removed"
        house = self.planned_house(cell)
        problem = self.house_problem(house)
        if problem:
            return {}, problem
        return self._as_step(dict.fromkeys(house.cells(), Terrain.BUILDING), {*self.houses, house}), "House built"

    # --- Undo and redo -----------------------------------------------------------------------
    def begin_stroke(self) -> None:
        """From now on all changes belong together, until end_stroke()."""
        self.end_stroke()
        self._stroke = Step(houses_before=self.houses)

    def end_stroke(self) -> None:
        step, self._stroke = self._stroke, None
        if step is None:
            return
        step.houses_after = self.houses
        step.before = {cell: old for cell, old in step.before.items() if self.draft.terrain_at(*cell) != old}
        step.after = {cell: self.draft.terrain_at(*cell) for cell in step.before}
        if step.before or step.houses_before != step.houses_after:
            self._undo = [*self._undo, step][-HISTORY:]
            self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> dict[Cell, Content]:
        """Take back the last step. Returns the changed cells."""
        self.end_stroke()
        if not self._undo:
            return {}
        step = self._undo.pop()
        self._redo.append(step)
        return self._set(step.before, step.houses_before)

    def redo(self) -> dict[Cell, Content]:
        self.end_stroke()
        if not self._redo:
            return {}
        step = self._redo.pop()
        self._undo.append(step)
        return self._set(step.after, step.houses_after)

    def _as_step(self, terrain: dict[Cell, Terrain], houses: Iterable[House] | None) -> dict[Cell, Content]:
        """Change the draft inside the present stroke, or as a step of its own."""
        alone = self._stroke is None
        if alone:
            self.begin_stroke()
        for cell in terrain:
            self._stroke.before.setdefault(cell, self.draft.terrain_at(*cell))
        changed = self._set(terrain, houses)
        if alone:
            self.end_stroke()
        return changed

    # --- Changing the draft --------------------------------------------------------------------
    def _set(self, terrain: dict[Cell, Terrain], houses: Iterable[House] | None = None) -> dict[Cell, Content]:
        """Give cells a terrain and the map its houses. Returns the new content of all cells that have changed."""
        wanted = dict(terrain)
        if houses is not None and set(houses) != set(self.houses):
            exchanged = set(houses) ^ set(self.houses)
            self.draft = replace(self.draft, houses=self._in_order(set(houses)))
            self._note_houses()
            # Trees beside a new house make room for it, those beside a removed one return to their place.
            for cell in (cell for house in exchanged for cell in house.cells(margin=1)):
                if self.draft.in_bounds(*cell):
                    wanted.setdefault(cell, self.draft.terrain_at(*cell))
        changed = {}
        for cell, kind in wanted.items():
            before, content = self.content(cell), self._new_content(cell, kind)
            if content != before or kind == Terrain.BUILDING:
                changed[cell] = content
            self._store(cell, content)
        self.changed_count = sum(1 for cell, (kind, _) in self.changes.items()
                                 if cell in self._other_houses or kind != self.original.terrain[cell[1], cell[0]])
        return changed

    def _new_content(self, cell: Cell, terrain: Terrain) -> Content:
        col, row = cell
        if terrain != self.original.terrain[row, col]:
            is_open = self._open_paths[row, col] and cell not in self._near_houses
            return terrain, create_plants(self.draft, col, row, terrain, is_open)
        terrain, props = self.original_content(cell)
        if props and cell in self._around_new_houses:
            props = make_room(self.draft, col, row, terrain, props)
        return terrain, props

    def _store(self, cell: Cell, content: Content) -> None:
        (col, row), (terrain, props), original, draft = cell, content, self.original, self.draft
        if content == self.original_content(cell) and cell not in self._other_houses:
            self.changes.pop(cell, None)
        else:
            self.changes[cell] = content
        growth, plantable = original.vegetation[row, col], original.plantable[row, col]
        if terrain != original.terrain[row, col]:
            if terrain in VEGETATION:  # the growth potential moves into the range that is usual for this terrain
                growth = np.clip(growth, *self._usual_growth[terrain])
            plantable = plantable or terrain in FOREST_TYPES
        draft.vegetation[row, col], draft.plantable[row, col] = growth, plantable
        draft.terrain[row, col] = terrain
        draft.tree_count[row, col] = len(props) if terrain in FOREST_TYPES else 0

    def _in_order(self, houses: set[House]) -> tuple[House, ...]:
        """Original houses first and in their order, so that the way to a map makes no difference."""
        old = tuple(house for house in self.original.houses if house in houses)
        if old == self.original.houses and len(houses) == len(old):
            return self.original.houses
        return old + tuple(sorted(houses - set(old), key=lambda house: (house.row, house.col)))

    def _note_houses(self) -> None:
        """Remember which cells lie around the present houses."""
        new = set(self.houses) - set(self.original.houses)
        self._around_houses = {cell for house in self.houses for cell in house.cells(margin=1)}
        self._near_houses = {cell for house in self.houses for cell in house.cells(margin=2)}
        self._around_new_houses = {cell for house in new for cell in house.cells(margin=1)}
        self._other_houses = {cell for house in set(self.houses) ^ set(self.original.houses) for cell in house.cells()}

    def edited_map(self) -> WorldMap:
        """The draft as a complete map. Everything outside the changed cells is taken over as it is."""
        cleared = {cell: content for cell, content in self.original.cleared.items()
                   if self.draft.terrain_at(*cell) == Terrain.FIREBREAK}
        return with_contents(self.draft, self.changes, cleared=cleared)


@lru_cache
def brush_shape(size: int) -> tuple[Cell, ...]:
    """Offsets (columns, rows) of all cells of a round brush: 1, 5, 21 or 37 cells.

    A quarter of a cell is added to the radius. Without it, single cells would stick out on four sides.
    """
    radius = size // 2
    offsets = range(-radius, radius + 1)
    return tuple((dx, dy) for dy in offsets for dx in offsets if math.hypot(dx, dy) <= radius + 0.25)


def _usual_growth(world: WorldMap, terrain: Terrain) -> tuple[float, float]:
    """Range in which the middle half of all cells with this terrain lies."""
    values = world.vegetation[world.terrain == terrain]
    if not len(values):  # this terrain does not exist yet: every value is acceptable
        return 0.0, 1.0
    low, high = np.quantile(values, (0.25, 0.75))
    return float(low), float(high)


def cells_between(start: tuple[float, float], end: tuple[float, float]) -> list[Cell]:
    """All cells touched by a straight line between two points (in cells), in order.

    The mouse only reports single positions; this fills the gaps of a quick movement. The line is
    divided at every grid line it crosses, and the middle of each section tells the cell.
    """
    (x0, y0), (x1, y1) = start, end
    crossings = {0.0, 1.0}
    for a, b in ((x0, x1), (y0, y1)):
        if a != b:
            crossings.update((line - a) / (b - a) for line in range(math.ceil(min(a, b)), math.floor(max(a, b)) + 1))
    sections = sorted(t for t in crossings if 0 <= t <= 1)
    cells = [_cell_at(x0 + (x1 - x0) * (a + b) / 2, y0 + (y1 - y0) * (a + b) / 2) for a, b in zip(sections, sections[1:])]
    return list(dict.fromkeys(cells + [_cell_at(x1, y1)]))  # without repetitions


def _cell_at(x: float, y: float) -> Cell:
    return math.floor(x), math.floor(y)
