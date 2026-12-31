"""Water, rocks, houses, undo and redo in the editor: rules without graphics, and pictures of the results."""

import numpy as np
import pytest
from test_painting import STROKES, build, burn, cells_of, data, finish_painting, paint, rgb

from firemind.editor import BRUSH_SIZES, EDITOR_TOOLS, ERASER, HOUSE_SIZES, HOUSE_TOOL, MapEditor
from firemind.rendering.map_painter import PX, MapPainter
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.simulation.firebreaks import build_firebreaks, remove_firebreaks
from firemind.world.environment import Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.scenario import differences
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import VEGETATION, Terrain
from firemind.world.world_map import props_by_cell, union_distance

DENSE, SPARSE, BUSHES, GRASS, WATER, ROCK = EDITOR_TOOLS[:6]
PROTECTED = Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING


def free_place(editor) -> tuple[int, int]:
    """A cell where a house of the present size can be built."""
    return next(cell for cell in cells_of(editor.draft, Terrain.GRASS) if not editor.house_problem(editor.planned_house(cell)))


# --- Water and rocks ----------------------------------------------------------------------------------

@pytest.mark.parametrize("tool", [WATER, ROCK], ids=["water", "rock"])
def test_water_and_rocks_follow_the_rules_of_the_generator(world, tool):
    before, editor = data(world), MapEditor(world)
    cells = [cell for cell in cells_of(world, *VEGETATION)][::7]
    changed = paint(editor, tool, cells)
    new, props = editor.edited_map(), props_by_cell(editor.edited_map())
    assert data(world) == before and changed
    for cell in changed:
        assert new.terrain_at(*cell) == tool.terrain and new.tree_count[cell[1], cell[0]] == 0
        assert (len(props.get(cell, ())) > 0) == (tool is ROCK)
    simulation = FireSimulation.for_world(new)
    assert all(simulation.state_at(*cell) == FireState.NON_FLAMMABLE and simulation.fuel[cell[1], cell[0]] == 0 for cell in changed)
    old, now = compute_statistics(world), compute_statistics(new)
    assert now.cells[tool.terrain] == old.cells[tool.terrain] + len(changed) and now.trees == len(new.trees)
    if tool is ROCK:
        assert set(changed) == set(cells)
        sizes = [{rock.size for rock in w.rocks} for w in (world, new)]
        assert sizes[1] <= {0, 1, 2}


def test_water_keeps_away_from_roads_and_houses(world):
    editor = MapEditor(world)
    paint(editor, WATER, [(x, y) for x in range(world.cols) for y in range(world.rows)])
    new = cells_of(editor.draft, Terrain.WATER)
    x, y = np.array([cell for cell in new if world.terrain_at(*cell) != Terrain.WATER]).T + 0.5
    if world.roads:
        assert union_distance(world.roads, x, y).max() <= -1.0
    near = {cell for house in world.houses for cell in house.cells(margin=1)}
    assert not near & {cell for cell in new if world.terrain_at(*cell) != Terrain.WATER}
    assert all(np.array_equal(editor.draft.terrain == t, world.terrain == t) for t in PROTECTED)


def test_rivers_can_be_filled_and_restored(one_world):
    editor, cells = MapEditor(one_world), cells_of(one_world, Terrain.WATER)
    assert set(paint(editor, SPARSE, cells)) == set(cells)
    assert compute_statistics(editor.edited_map()).cells[Terrain.WATER] == 0
    paint(editor, ERASER, cells)
    assert not editor.has_changes and data(editor.edited_map()) == data(one_world)


def test_painted_water_stops_fire(one_world):
    editor = MapEditor(one_world)
    row, col = np.argwhere(one_world.terrain == Terrain.DENSE_FOREST)[150].tolist()
    ring = [(col + dx, row + dy) for dx in range(-3, 4) for dy in range(-3, 4) if max(abs(dx), abs(dy)) == 3]
    ring = [cell for cell in ring if one_world.in_bounds(*cell)]
    paint(editor, WATER, ring)
    paint(editor, ROCK, ring)  # where water is not allowed; rocks replace the water as well
    simulation = FireSimulation.for_world(editor.edited_map())
    assert simulation.ignite(col, row)
    while simulation.is_active:
        simulation.step()
    rows, cols = np.nonzero(simulation.state == FireState.BURNED)
    assert abs(rows - row).max() < 3 and abs(cols - col).max() < 3


# --- Houses ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", HOUSE_SIZES)
def test_houses_are_built_and_removed(one_world, size):
    editor = MapEditor(one_world)
    editor.tool, editor.house_size = HOUSE_TOOL, size
    cell = free_place(editor)
    house = editor.planned_house(cell)
    changed, message = editor.click_house(cell)
    assert message == "House built" and house in editor.houses and set(house.cells()) <= set(changed)
    assert editor.changed_count == size[0] * size[1]
    world = editor.edited_map()
    assert all(world.terrain_at(*c) == Terrain.BUILDING for c in house.cells())
    assert compute_statistics(world).buildings == len(one_world.houses) + 1
    simulation = FireSimulation.for_world(world)
    assert sum(simulation.damage.count().values()) == len(world.houses)
    assert all(simulation.state_at(*c) == FireState.NON_FLAMMABLE for c in house.cells())
    corner = house.col + house.cols - 1, house.row + house.rows - 1  # every cell of the house works
    assert editor.click_house(corner)[1] == "House removed"
    assert not editor.has_changes and data(editor.edited_map()) == data(one_world)


def test_houses_never_overlap_and_keep_their_distance(one_world):
    editor, built, refused = MapEditor(one_world), 0, set()
    editor.tool, rng = HOUSE_TOOL, np.random.default_rng(3)
    for _ in range(1500):
        editor.house_size = HOUSE_SIZES[int(rng.integers(4))]
        cell = int(rng.integers(-1, 61)), int(rng.integers(-1, 41))
        if editor.house_at(cell):
            continue
        count = len(editor.houses)
        changed, message = editor.click_house(cell)
        assert (len(editor.houses) == count + 1) == bool(changed) == (message == "House built")
        built += bool(changed)
        refused |= {message} - {"House built"}
    assert built > 30 and len(refused) >= 5  # border, terrain, other house, water, road
    covered = np.zeros_like(one_world.terrain, dtype=int)
    for house in editor.houses:
        for col, row in house.cells():
            covered[row, col] += 1
    assert covered.max() == 1 and np.array_equal(covered == 1, editor.draft.terrain == Terrain.BUILDING)
    for i, house in enumerate(editor.houses):
        others = {cell for other in editor.houses[:i] + editor.houses[i + 1:] for cell in other.cells()}
        assert house in one_world.houses or not others & set(house.cells(margin=1))
    for terrain in (Terrain.ROAD, Terrain.BRIDGE, Terrain.WATER):
        assert np.array_equal(editor.draft.terrain == terrain, one_world.terrain == terrain)
    # The new houses, too, are safe from the brush.
    before = editor.draft.terrain == Terrain.BUILDING
    paint(editor, DENSE, [(x, y) for x in range(60) for y in range(40)])
    assert np.array_equal(editor.draft.terrain == Terrain.BUILDING, before)


def test_original_houses_can_be_removed_and_erased_back(one_world):
    editor, house = MapEditor(one_world), one_world.houses[0]
    editor.tool = HOUSE_TOOL
    editor.click_house((house.col, house.row))
    assert house not in editor.houses and all(editor.draft.terrain_at(*cell) == Terrain.GRASS for cell in house.cells())
    paint(editor, BUSHES, house.cells())
    restored = paint(editor, ERASER, [(house.col, house.row)])  # one cell brings back the whole house
    assert set(house.cells()) <= set(restored) and not editor.has_changes
    assert data(editor.edited_map()) == data(one_world)


# --- Undo and redo -----------------------------------------------------------------------------------------

def state_of(editor) -> tuple:
    return dict(editor.changes), editor.houses, editor.changed_count, data(editor.draft)[:4]


def random_steps(editor, rng, count):
    """Strokes with all tools; yields after every completed operation."""
    for _ in range(count):
        editor.tool = EDITOR_TOOLS[int(rng.integers(len(EDITOR_TOOLS)))]
        editor.brush_size = int(rng.choice(BRUSH_SIZES))
        editor.house_size = HOUSE_SIZES[int(rng.integers(4))]
        if editor.tool is HOUSE_TOOL:
            editor.click_house((int(rng.integers(60)), int(rng.integers(40))))
        else:
            editor.begin_stroke()
            x, y = rng.integers(0, (60, 40)).tolist()
            for i in range(int(rng.integers(1, 9))):
                editor.paint(editor.cells_under_brush(x + i, y))
            editor.end_stroke()
        yield


def test_undo_and_redo_restore_every_state(one_world):
    editor, rng = MapEditor(one_world), np.random.default_rng(9)
    states = [state_of(editor)]
    for _ in random_steps(editor, rng, 90):
        if state_of(editor) != states[-1]:
            states.append(state_of(editor))
    assert len(states) > 50
    for state in states[-2::-1]:
        assert editor.can_undo and editor.undo() is not None
        assert state_of(editor) == state
    assert not editor.can_undo and editor.undo() == {} and not editor.has_changes
    for state in states[1:]:
        editor.redo()
        assert state_of(editor) == state
    assert not editor.can_redo and editor.redo() == {}


def test_a_stroke_is_one_step_and_a_new_one_ends_redo(one_world):
    editor, cells = MapEditor(one_world), cells_of(one_world, Terrain.DENSE_FOREST)[:9]
    editor.tool = GRASS
    editor.begin_stroke()
    for cell in cells:
        editor.paint([cell])
    editor.end_stroke()
    assert editor.changed_count == 9
    editor.begin_stroke()  # a click that changes nothing is not a step
    editor.paint(cells)
    editor.end_stroke()
    assert set(editor.undo()) == set(cells) and not editor.can_undo and editor.can_redo
    paint(editor, BUSHES, cells[:1])
    assert not editor.can_redo and editor.changed_count == 1


def test_undo_during_a_stroke_takes_back_the_stroke(one_world):
    editor, cells = MapEditor(one_world), cells_of(one_world, Terrain.DENSE_FOREST)[:4]
    editor.tool = GRASS
    editor.begin_stroke()
    editor.paint(cells)
    editor.undo()
    assert not editor.has_changes


# --- Pictures ------------------------------------------------------------------------------------------------

def show(renderer, editor, changed):
    for cell, content in changed.items():
        renderer.edit_cell(cell, *content, is_original=cell not in editor.changes)
    renderer.edit_houses(editor.houses, editor.original.houses)


def disc(col, row, radius):
    return [(x, y) for x in range(col - radius, col + radius + 1) for y in range(row - radius, row + radius + 1)
            if np.hypot(x - col, y - row) <= radius + 0.25]


@pytest.fixture(scope="module", params=[(8, Environment.MIXED), (3, Environment.DRY)], ids=["mixed", "dry"])
def edited(request):
    """Ponds, a filled river, rocks, houses and firebreaks made in small steps, and the same map painted at once.
    Tufts of grass are left out: those of generated cells come from one sequence for the whole map."""
    seed, environment = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MapPainter, "_cell_details", lambda *args: [])
        world = generate_world(seed, MapConfig(size=MapSize.SMALL, environment=environment))
        renderer, editor = build(world), MapEditor(world)
        original = rgb(renderer.levels[PX])
        river = cells_of(world, Terrain.WATER)
        strokes = [*STROKES[:3], (WATER, disc(8, 24, 3)), (WATER, [(x, 17) for x in range(3, 20)]), (ROCK, disc(30, 22, 3)),
                   (GRASS, river[len(river) // 2:len(river) // 2 + 12]), (WATER, disc(33, 5, 2)), (ERASER, disc(8, 26, 1))]
        for tool, cells in strokes:
            cells = [cell for cell in cells if world.in_bounds(*cell)]
            for i in range(0, len(cells), 5):
                show(renderer, editor, paint(editor, tool, cells[i:i + 5]))
                renderer._paint_edits(renderer.painter.whole)
        editor.tool = HOUSE_TOOL
        for size in HOUSE_SIZES:
            editor.house_size = size
            show(renderer, editor, editor.click_house(free_place(editor))[0])
        if world.houses:
            show(renderer, editor, editor.click_house((world.houses[0].col, world.houses[0].row))[0])
        finish_painting(renderer)
        renderer.keep_edits(editor.changes)
        before_firebreaks = editor.edited_map()
        simulation = FireSimulation.for_world(before_firebreaks)
        picture = rgb(renderer.levels[PX])
        cells = cells_of(before_firebreaks, *VEGETATION)
        line = [cell for cell in cells if cell[0] == 24 or cell[1] == 12]
        final, changed = build_firebreaks(before_firebreaks, simulation, line)
        renderer.change_cells(changed)
        finish_painting(renderer)
        yield world, original, picture, before_firebreaks, renderer, final


def close_to(a, b, limit=4, mean=0.1) -> None:
    difference = np.abs(a - b)
    assert difference.max() <= limit and difference.mean() < mean


def test_steps_and_scratch_give_the_same_picture(edited):
    """A renderer that receives everything at once, as after loading a scenario, shows the same."""
    world, original, _, _, renderer, final = edited
    loaded = build(world)
    list(loaded.replace_contents(differences(final, world), final.houses))
    finish_painting(loaded)
    close_to(rgb(renderer.levels[PX]), rgb(loaded.levels[PX]))
    assert (np.abs(rgb(loaded.levels[PX]) - original) > 8).any(axis=2).mean() > 0.1
    for state in (FireState.BURNING, FireState.BURNED):
        close_to(burn(renderer, final, state), burn(loaded, final, state))


def test_firebreaks_disappear_without_a_trace(edited):
    _, _, picture, before, renderer, final = edited
    burn(renderer, final, FireState.UNBURNED)
    simulation = FireSimulation.for_world(final)
    restored, changed = remove_firebreaks(final, simulation, list(final.cleared))
    renderer.change_cells(changed)
    finish_painting(renderer)
    close_to(rgb(renderer.levels[PX]), picture, 4, 0.05)
    _, changed = build_firebreaks(restored, simulation, list(final.cleared))
    renderer.change_cells(changed)  # the next test expects them again
    finish_painting(renderer)


def test_cancelling_brings_back_every_pixel(edited):
    world = edited[0]
    renderer, editor = build(world), MapEditor(world)
    before = rgb(renderer.levels[PX])
    for tool, cells in ((WATER, disc(8, 24, 3)), (ROCK, disc(30, 22, 3)), (GRASS, cells_of(world, Terrain.WATER))):
        show(renderer, editor, paint(editor, tool, cells))
    editor.tool = HOUSE_TOOL
    show(renderer, editor, editor.click_house(free_place(editor))[0])
    finish_painting(renderer)
    assert not np.array_equal(rgb(renderer.levels[PX]), before)
    while editor.can_undo:
        show(renderer, editor, editor.undo())
    finish_painting(renderer)
    assert not editor.has_changes and np.array_equal(rgb(renderer.levels[PX]), before)


def test_new_water_and_bare_earth_look_like_water_and_earth(edited):
    *_, renderer, final = edited
    image = burn(renderer, final, FireState.BURNED)
    middle = image[8 * PX:9 * PX, 23 * PX:24 * PX].mean(axis=(0, 1))
    assert middle[2] > middle[0] + 30  # blue, and not blackened by the fire around it
    # The curved bank of a river can reach into the cells beside it, so these are left out.
    firebreaks = [(col, row) for col, row in final.cleared
                  if not (final.terrain[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2] == Terrain.WATER).any()]
    colors = np.array([image[c * PX + 12:c * PX + 20, r * PX + 12:r * PX + 20].mean(axis=(0, 1)) for c, r in firebreaks])
    assert len(colors) > 20 and (colors[:, 0] > colors[:, 2]).all()  # brown
