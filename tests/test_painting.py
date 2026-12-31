"""Painting vegetation in the editor: rules, brush strokes, pictures, applying, cancelling and burning."""

import numpy as np
import pygame
import pytest

from firemind import app as app_module
from firemind.app import App
from firemind.editor import EDITOR_TOOLS, MapEditor, cells_between
from firemind.rendering.map_painter import PX, MapPainter
from firemind.rendering.sprites import sprite_library
from firemind.rendering.world_renderer import LEVELS, WorldRenderer
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.tools import INSPECT
from firemind.world.environment import Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.planting import PAINTABLE, create_plants
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import FOREST_TYPES, VEGETATION, Terrain
from firemind.world.world_map import TREE_RADIUS, props_by_cell, union_distance

DENSE, SPARSE, BUSHES, GRASS, WATER = EDITOR_TOOLS[:5]
READY = DENSE, SPARSE, BUSHES, GRASS
PLANTS_PER_CELL = {Terrain.DENSE_FOREST: (3, 4), Terrain.SPARSE_FOREST: (1, 2), Terrain.BUSH: (2, 4), Terrain.GRASS: (0, 0)}
GRIDS = "terrain", "vegetation", "plantable", "tree_count"


def cells_of(world, *terrains) -> list[tuple[int, int]]:
    return [(int(col), int(row)) for row, col in np.argwhere(np.isin(world.terrain, terrains))]


def paint(editor, tool, cells) -> dict:
    editor.tool = tool
    return editor.paint(cells)


def data(world) -> tuple:
    return tuple(getattr(world, name).tobytes() for name in GRIDS) + (world.trees, world.bushes, world.rocks, world.houses)


# --- Rules, without graphics ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool", READY, ids=lambda tool: tool.label)
def test_painted_cells_follow_the_rules_of_the_generator(one_world, tool):
    before, editor = data(one_world), MapEditor(one_world)
    cells = [cell for cell in cells_of(one_world, *VEGETATION) if one_world.terrain_at(*cell) != tool.terrain][::3]
    changed = paint(editor, tool, cells)
    world, low_high = editor.edited_map(), PLANTS_PER_CELL[tool.terrain]
    assert list(changed) == cells and data(one_world) == before
    plants, original = props_by_cell(world), props_by_cell(one_world)
    usual = one_world.vegetation[one_world.terrain == tool.terrain]
    for col, row in cells:
        count = len(plants.get((col, row), ()))
        assert world.terrain_at(col, row) == tool.terrain and low_high[0] <= count <= low_high[1]
        assert world.tree_count[row, col] == (count if tool.terrain in FOREST_TYPES else 0)
        assert usual.min() <= world.vegetation[row, col] <= usual.max()
        assert world.plantable[row, col] or tool.terrain not in FOREST_TYPES
    assert set(np.unique([len(plants.get(cell, ())) for cell in cells])) == set(range(low_high[0], low_high[1] + 1))
    # Everything else is untouched.
    others = np.ones(world.terrain.shape, dtype=bool)
    others[tuple(np.array(cells).T[::-1])] = False
    assert all(np.array_equal(getattr(world, name)[others], getattr(one_world, name)[others]) for name in GRIDS)
    assert {c: p for c, p in plants.items() if c not in changed} == {c: p for c, p in original.items() if c not in changed}
    assert world.rocks == one_world.rocks and world.houses is one_world.houses and world.roads is one_world.roads


def test_trees_are_distributed_like_generated_ones(one_world):
    """Paint every dense cell as a stranger would and compare species, sizes and variants."""
    cells = [cell for cell in cells_of(one_world, Terrain.DENSE_FOREST)]
    generated = [tree for cell in cells for tree in props_by_cell(one_world)[cell]]
    painted = [tree for col, row in cells for tree in create_plants(one_world, col, row, Terrain.DENSE_FOREST)]
    assert len(painted) == pytest.approx(len(generated), rel=0.05)
    for value in ("kind", "size", "variant"):
        shares = [np.bincount([getattr(tree, value) for tree in trees], minlength=5) / len(trees) for trees in (generated, painted)]
        assert np.abs(shares[0] - shares[1]).max() < 0.06, value
    offsets = np.array([(tree.x % 1, tree.y % 1) for tree in painted])
    assert len(np.unique(offsets.round(3), axis=0)) > 0.95 * len(offsets)  # no repeating pattern


@pytest.mark.parametrize("terrain", [Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING])
def test_protected_terrain_cannot_be_painted(terrain):
    world = generate_world(42, MapConfig())
    editor, cells = MapEditor(world), cells_of(world, terrain)
    assert cells
    for tool in EDITOR_TOOLS:
        assert paint(editor, tool, cells) == {} and editor.problem(cells[0])
    assert not editor.has_changes and data(editor.edited_map()) == data(world)


def test_repainting_changes_nothing_and_painting_back_restores_the_original(one_world):
    editor, cell = MapEditor(one_world), cells_of(one_world, Terrain.DENSE_FOREST)[30]
    assert paint(editor, DENSE, [cell]) == {} and not editor.has_changes
    first = paint(editor, BUSHES, [cell])
    assert first and paint(editor, BUSHES, [cell]) == {} and editor.changes == first
    paint(editor, SPARSE, [cell])
    assert paint(editor, BUSHES, [cell]) == first  # the same bushes again
    assert paint(editor, DENSE, [cell]) == {cell: (Terrain.DENSE_FOREST, props_by_cell(one_world)[cell])}
    assert not editor.has_changes and data(editor.edited_map()) == data(one_world)


def test_the_order_of_painting_does_not_matter(one_world):
    cells, results = cells_of(one_world, *PAINTABLE)[100:160], []
    for order in (cells, cells[::-1]):
        editor = MapEditor(one_world)
        for cell in order:
            paint(editor, READY[sum(cell) % 4], [cell])
        results.append(editor.changes)
    assert results[0] == results[1]


@pytest.mark.parametrize("settings", [{}, {"rivers": 2, "roads": 3, "villages": 2}, {"roads": 0}])
def test_painted_trees_keep_away_from_roads_water_and_houses(settings):
    world = generate_world(12, MapConfig(**settings))
    trees = [tree for cell in cells_of(world, *VEGETATION) for tree in create_plants(world, *cell, Terrain.DENSE_FOREST)]
    x, y, radius = np.array([(tree.x, tree.y, TREE_RADIUS[tree.size]) for tree in trees]).T
    cell_ids = {(int(tree.x), int(tree.y)) for tree in trees}
    assert cell_ids == set(cells_of(world, *VEGETATION))  # no tree has left its cell
    for paths in (world.roads, world.rivers):
        overlap = union_distance(paths, x, y) + radius
        assert (overlap > 0.15).mean() < 0.01 and overlap.max() < 0.6  # only cells that are almost completely road
    for house in world.houses:
        dx = np.maximum(np.maximum(house.col - x, x - house.col - house.cols), 0)
        dy = np.maximum(np.maximum(house.row - y, y - house.row - house.rows), 0)
        assert (np.hypot(dx, dy) - radius).min() > -0.2


def test_statistics_of_the_edited_map(one_world):
    editor, old = MapEditor(one_world), compute_statistics(one_world)
    paint(editor, GRASS, cells_of(one_world, Terrain.DENSE_FOREST)[:20])
    lost = int(one_world.tree_count.sum() - editor.draft.tree_count.sum())
    new = compute_statistics(editor.edited_map())
    assert new.cells[Terrain.DENSE_FOREST] == old.cells[Terrain.DENSE_FOREST] - 20
    assert new.cells[Terrain.GRASS] == old.cells[Terrain.GRASS] + 20
    assert new.trees == old.trees - lost == len(editor.edited_map().trees) and lost >= 60
    assert new.buildings == old.buildings and new.total_cells == old.total_cells


def test_lines_have_no_gaps():
    assert cells_between((3.2, 4.7), (3.4, 4.1)) == [(3, 4)]
    assert cells_between((0.5, 0.5), (3.5, 0.5)) == [(0, 0), (1, 0), (2, 0), (3, 0)]
    assert cells_between((2.5, 3.5), (2.5, 1.5)) == [(2, 3), (2, 2), (2, 1)]
    rng = np.random.default_rng(4)
    for start, end in rng.uniform(-3, 40, (300, 2, 2)).tolist():
        cells = cells_between(start, end)
        assert cells[0] == tuple(int(np.floor(v)) for v in start) and cells[-1] == tuple(int(np.floor(v)) for v in end)
        assert len(set(cells)) == len(cells)
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(cells, cells[1:]))  # neighbours share an edge
        samples = {tuple(np.floor(np.add(start, np.subtract(end, start) * t)).astype(int).tolist()) for t in np.linspace(0, 1, 200)}
        assert samples <= set(cells)


# --- Pictures: edited in small steps = painted from scratch ----------------------------------------------

def build(world) -> WorldRenderer:
    if not pygame.display.get_init() or pygame.display.get_surface() is None:
        pygame.display.init()
        pygame.display.set_mode((50, 50))
    renderer = WorldRenderer(world, sprite_library(world.config.environment))
    list(renderer.build())
    return renderer


def rgb(image) -> np.ndarray:
    return pygame.surfarray.array3d(image).astype(int)


def edit(renderer, editor, tool, cells) -> None:
    for cell, content in paint(editor, tool, cells).items():
        renderer.edit_cell(cell, *content)


def finish_painting(renderer) -> None:
    while renderer._outdated.any():
        renderer._paint_edits(renderer.painter.whole)


def burn(renderer, world, state=FireState.BURNED) -> np.ndarray:
    simulation = FireSimulation.for_world(world)
    simulation.state[simulation.state == FireState.UNBURNED] = state
    simulation.version += 1
    landscape = renderer.landscape
    landscape.update(simulation, renderer.painter.whole, True)
    while landscape._waiting:
        landscape.update(simulation, renderer.painter.whole, True)
    image = rgb(renderer.levels[PX])
    landscape.update(FireSimulation.for_world(world), renderer.painter.whole, True)
    return image


STROKES = ((DENSE, [(x, 9) for x in range(4, 30)]), (GRASS, [(x, y) for x in range(8, 15) for y in range(10, 14)]),
           (BUSHES, [(20, y) for y in range(2, 26)]), (SPARSE, [(x, 20) for x in range(1, 39)]), (DENSE, [(0, 0), (39, 29)]))


@pytest.fixture(scope="module", params=[(8, Environment.MIXED), (3, Environment.DRY)], ids=["mixed", "dry"])
def edited(request):
    """A small map edited step by step, and the same edited map painted from scratch, both without tufts of grass
    (those of generated cells come from one sequence for the whole map)."""
    seed, environment = request.param
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MapPainter, "_cell_details", lambda *args: [])
        world = generate_world(seed, MapConfig(size=MapSize.SMALL, environment=environment))
        renderer, editor = build(world), MapEditor(world)
        for tool, cells in STROKES:
            for i in range(0, len(cells), 4):
                edit(renderer, editor, tool, cells[i:i + 4])
                renderer._paint_edits(renderer.painter.whole)  # like a single frame between two mouse events
        renderer.keep_edits(editor.changes)
        yield renderer, build(editor.edited_map()), editor.edited_map()


def test_edited_map_looks_as_if_it_had_been_generated_that_way(edited):
    step_by_step, from_scratch, _ = edited
    for cell in LEVELS:
        difference = np.abs(rgb(step_by_step.levels[cell]) - rgb(from_scratch.levels[cell]))
        limit = 3 if cell == PX else 10  # the smaller sizes are scaled in blocks
        assert difference.max() <= limit and difference.mean() < 0.3, cell


def test_edited_map_burns_as_if_it_had_been_generated_that_way(edited):
    step_by_step, from_scratch, world = edited
    assert np.array_equal(step_by_step.effects.fuel, from_scratch.effects.fuel)
    for state in (FireState.BURNING, FireState.BURNED):
        difference = np.abs(burn(step_by_step, world, state) - burn(from_scratch, world, state))
        assert difference.max() <= 4 and difference.mean() < 0.1, state


@pytest.fixture(scope="module")
def renderer():
    return build(generate_world(8, MapConfig(size=MapSize.SMALL)))


def test_only_the_surroundings_of_a_painted_cell_change(renderer):
    world = renderer.world
    before = rgb(renderer.levels[PX])
    for tool in READY:
        cell = next(c for c in cells_of(world, *PAINTABLE)[400:] if world.terrain_at(*c) != tool.terrain)
        editor = MapEditor(world)
        edit(renderer, editor, tool, [cell])
        finish_painting(renderer)
        x, y = np.nonzero((rgb(renderer.levels[PX]) != before).any(axis=2))
        assert len(x) > 500
        assert x.min() >= (cell[0] - 2) * PX and x.max() < (cell[0] + 3) * PX
        assert y.min() >= (cell[1] - 2) * PX and y.max() < (cell[1] + 3) * PX
        renderer.cancel_edits({cell: editor.original_content(cell)})
        assert np.array_equal(rgb(renderer.levels[PX]), before)


def test_painted_areas_have_no_square_borders(renderer):
    """Neighbouring pixels differ across the border of a cell as much as anywhere else."""
    world, editor = renderer.world, MapEditor(renderer.world)
    cells = [(x, y) for x in range(5, 35) for y in range(4, 26)]
    for tool in (GRASS, SPARSE):
        edit(renderer, editor, tool, [cell for cell in cells if (cell[0] // 3 + cell[1] // 3) % 2 == (tool is GRASS)])
    finish_painting(renderer)
    image = rgb(renderer.levels[PX])[5 * PX:35 * PX, 4 * PX:26 * PX]
    for axis in (0, 1):
        steps = np.abs(np.diff(image, axis=axis)).mean(axis=(1 - axis, 2))
        assert steps[PX - 1::PX].mean() < steps.mean() * 1.10
    renderer.cancel_edits({cell: editor.original_content(cell) for cell in editor.changes})


def test_painted_cells_do_not_look_alike(renderer):
    world, editor = renderer.world, MapEditor(renderer.world)
    cells = [cell for cell in cells_of(world, Terrain.GRASS) if 2 < cell[0] < 37 and 2 < cell[1] < 27][:25]
    edit(renderer, editor, DENSE, cells)
    finish_painting(renderer)
    image = rgb(renderer.levels[PX])
    pictures = [image[x * PX:(x + 1) * PX, y * PX:(y + 1) * PX] for x, y in cells]
    assert min(np.abs(a - b).mean() for i, a in enumerate(pictures) for b in pictures[:i]) > 10
    renderer.cancel_edits({cell: editor.original_content(cell) for cell in editor.changes})


# --- Application -------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def running_app():
    application = App(seed=8)
    load(application)
    yield application
    pygame.quit()


@pytest.fixture
def app(running_app):
    """Every test begins with the generated map in the editor."""
    for dialog in running_app._dialogs:
        dialog.close()
    running_app.cancel_editing()
    running_app.reset_map()
    load(running_app)
    running_app.set_speed(1)
    running_app.camera.fit(animate=False)
    press(running_app, pygame.K_e)
    assert running_app.editor
    return running_app


def load(app):
    for _ in range(500):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def post(app, kind, **values):
    pygame.event.post(pygame.event.Event(kind, **values))
    app.step(0)


def press(app, key):
    post(app, pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0)


def place(app, cell):
    return tuple(round(v) for v in app.camera.world_to_screen(cell[0] + 0.5, cell[1] + 0.5))


def button(app, kind, position, number=1):
    post(app, kind, pos=position, button=number)


def move(app, position, held=0):
    post(app, pygame.MOUSEMOTION, pos=position, rel=(0, 0), buttons=tuple(int(held == n) for n in (1, 2, 3)))


def click(app, position):
    button(app, pygame.MOUSEBUTTONDOWN, position)
    button(app, pygame.MOUSEBUTTONUP, position)


def stroke(app, tool, *cells):
    app.select_editor_tool(tool)
    button(app, pygame.MOUSEBUTTONDOWN, place(app, cells[0]))
    for cell in cells[1:]:
        move(app, place(app, cell), held=1)
    button(app, pygame.MOUSEBUTTONUP, place(app, cells[-1]))


def pictures(app) -> dict[int, bytes]:
    for cell in LEVELS:
        app.renderer.landscape.bring_up_to_date(cell)
    return {cell: pygame.image.tobytes(image, "RGB") for cell, image in app.renderer.levels.items()}


def zoom(app, scale, cell):
    camera = app.camera
    camera.scale = camera._target_scale = max(scale, camera.min_scale)
    camera._target_centre, camera.x, camera.y = None, cell[0] + 0.5, cell[1] + 0.5
    camera._clamp()
    app.step(0)


def test_a_click_paints_exactly_one_cell(app):
    world = app.state.world
    for tool in READY:
        cell = next(c for c in cells_of(world, *PAINTABLE)[300:]
                    if world.terrain_at(*c) != tool.terrain and c not in app.editor.changes)
        before = set(app.editor.changes)
        app.select_editor_tool(tool)
        click(app, place(app, cell))
        assert set(app.editor.changes) - before == {cell} and app.editor.draft.terrain_at(*cell) == tool.terrain
    move(app, place(app, (0, 0)))
    assert len(app.editor.changes) == 4  # moving without a button does not paint


def test_a_quick_stroke_leaves_no_gaps(app):
    stroke(app, GRASS, (3, 30), (56, 33), (40, 5))
    draft = app.editor.draft
    for start, end in (((3, 30), (56, 33)), ((56, 33), (40, 5))):
        cells = cells_between(*(app.camera.screen_to_world(*place(app, cell)) for cell in (start, end)))
        assert len(cells) > 40
        assert all(draft.terrain_at(*cell) == Terrain.GRASS or cell in cells_of(app.state.world, *set(Terrain) - set(PAINTABLE))
                   for cell in cells)
    painted = np.argwhere(draft.terrain != app.state.world.terrain)
    assert len(painted) > 20
    protected = ~np.isin(app.state.world.terrain, PAINTABLE)
    assert np.array_equal(draft.terrain[protected], app.state.world.terrain[protected])  # crossed, but unchanged


def test_holding_the_button_paints_while_the_map_moves(app):
    zoom(app, 40, (30, 33))
    x, y = place(app, (30, 33))
    app.select_editor_tool(GRASS)
    app.editor.tool = DENSE if app.editor.draft.terrain_at(30, 33) != Terrain.DENSE_FOREST else GRASS
    button(app, pygame.MOUSEBUTTONDOWN, (x, y))
    app.camera.pan(-120, 0)  # three cells
    app.step(0)
    terrain = app.editor.tool.terrain
    assert all(app.editor.draft.terrain_at(col, 33) in (terrain, *set(Terrain) - set(PAINTABLE)) for col in range(30, 34))
    button(app, pygame.MOUSEBUTTONUP, (x, y))
    changes = dict(app.editor.changes)
    app.camera.pan(-120, 0)
    app.step(0)
    assert app.editor.changes == changes and app._brush is None


def test_nothing_is_painted_through_panels(app):
    ui, view = app.interface, app.interface.layout.viewport
    app.select_editor_tool(GRASS)
    zoom(app, 60, (30, 20))  # the map continues below the panels
    for position in (ui.layout.left.center, ui.layout.right.center, ui.layout.top.center, ui.layout.simulation.center,
                     ui.editor_panel.details_box.center, ui.zoom_in.rect.center):
        button(app, pygame.MOUSEBUTTONDOWN, position)
        move(app, view.center, held=1)  # a stroke has to begin on the map
        button(app, pygame.MOUSEBUTTONUP, view.center)
        app.editor.tool = GRASS
        assert not app.editor.has_changes
    for _ in range(300):
        app.camera.update(1 / 60)
    zoom(app, 60, (30, 20))
    # A stroke that leaves the map and comes back elsewhere paints only what can be seen.
    button(app, pygame.MOUSEBUTTONDOWN, view.center)
    move(app, (view.right + 150, view.centery), held=1)
    move(app, (view.right + 150, view.bottom + 30), held=1)
    move(app, (view.centerx, view.bottom + 30), held=1)
    button(app, pygame.MOUSEBUTTONUP, (view.centerx, view.bottom + 30))
    assert app._brush is None and app.editor.has_changes
    for cell in app.editor.changes:
        x, y = app.camera.world_to_screen(*cell)
        assert view.colliderect((x, y, 60, 60)), cell


@pytest.mark.parametrize("number", [2, 3])
def test_other_buttons_move_the_map_without_painting(app, number):
    zoom(app, 40, (30, 20))
    view, x = app.interface.layout.viewport, app.camera.x
    app.select_editor_tool(GRASS)
    button(app, pygame.MOUSEBUTTONDOWN, view.center, number)
    move(app, (view.centerx - 80, view.centery), held=number)
    assert app.cursor == "drag" and app.camera.x == pytest.approx(x + 2) and not app.editor.has_changes
    click(app, view.center)  # the left button has no effect meanwhile
    assert not app.editor.has_changes and app._dragging
    button(app, pygame.MOUSEBUTTONUP, view.center, number)
    assert not app._dragging and app._drag_start is None


def test_a_release_outside_the_window_ends_the_stroke(app):
    start = cells_of(app.state.world, Terrain.DENSE_FOREST)[100]
    app.select_editor_tool(GRASS)
    button(app, pygame.MOUSEBUTTONDOWN, place(app, start))
    changes = dict(app.editor.changes)
    move(app, place(app, (50, 35)))  # no button is reported any more
    move(app, place(app, (10, 35)))
    assert app.editor.changes == changes and app._brush is None
    button(app, pygame.MOUSEBUTTONDOWN, place(app, start))
    post(app, pygame.WINDOWFOCUSLOST)
    assert app._brush is None


@pytest.mark.parametrize("terrain", [Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING])
def test_protected_cells_show_the_invalid_cursor_and_a_red_mark(app, terrain, monkeypatch):
    drawn = []
    art = app_module.editor_art(app.state.world.config.environment)
    monkeypatch.setattr(art, "draw_preview", lambda screen, camera, cells: drawn.extend(cells))
    frames, marked = [], []
    monkeypatch.setattr(app_module, "draw_protected", lambda screen, camera, cells: marked.extend(cells))
    monkeypatch.setattr(app.renderer, "_draw_cell_frame", lambda *args: frames.append(args))
    cell = cells_of(app.state.world, terrain)[0]
    for tool in READY:
        app.select_editor_tool(tool)
        move(app, place(app, cell))
        assert app.cursor == "invalid" and not drawn and not frames and set(marked) == {cell}
        click(app, place(app, cell))
        assert "protected" in app.status and not app.editor.has_changes
    app.select_editor_tool(DENSE)
    grass = cells_of(app.state.world, Terrain.GRASS)[60]
    move(app, place(app, grass))
    assert app.cursor == "crosshair" and drawn and frames


@pytest.mark.parametrize("size", MapSize)
def test_every_map_size_and_zoom(app, size):
    app.cancel_editing()
    app.generate_map(5, MapConfig(size=size))
    load(app)
    press(app, pygame.K_e)
    world, rng, painted = app.state.world, np.random.default_rng(1), set()
    for scale in (0, 24, 33, 64, 96):
        for tool in READY:
            candidates = [c for c in cells_of(world, *PAINTABLE) if app.editor.draft.terrain_at(*c) != tool.terrain]
            cell = candidates[int(rng.integers(len(candidates)))]
            zoom(app, scale, cell)
            app.select_editor_tool(tool)
            before = app.editor.draft.terrain.copy()
            click(app, place(app, cell))
            changed = np.argwhere(app.editor.draft.terrain != before).tolist()
            assert changed == [[cell[1], cell[0]]]
            for _ in range(4):
                app.step(0)
            assert not app.renderer._outdated.any()
            # The window shows what is stored in the large picture.
            view = app.interface.layout.viewport
            area = pygame.Rect(0, 0, max(4, round(app.camera.scale) - 8), max(4, round(app.camera.scale) - 8))
            area.center = place(app, cell)
            app.time, app.mouse = 0.0, (-1, -1)
            app.step(0)
            shown = rgb(app.screen.subsurface(area.clip(view))).mean(axis=(0, 1))
            stored = rgb(app.renderer.levels[PX].subsurface((cell[0] * PX, cell[1] * PX, PX, PX))).mean(axis=(0, 1))
            assert np.abs(shown - stored).max() < 25
    app.cancel_editing()
    app.generate_map(8, MapConfig())  # the map of the other tests
    load(app)


# --- Cancel, apply and reset ---------------------------------------------------------------------------------

@pytest.mark.parametrize("leave", ["cancel", "escape"])
@pytest.mark.parametrize("wait", [False, True], ids=["at once", "after painting"])
def test_cancelling_discards_everything(app, leave, wait):
    world, statistics, fire, before = app.state.world, app.state.statistics, app.state.fire, pictures(app)
    content, random_state = data(world), str(fire.simulation._random.bit_generator.state)
    for i, tool in enumerate(READY):
        stroke(app, tool, (5, 8 + 6 * i), (50, 10 + 6 * i))
    for _ in range(200 if wait else 0):
        app.step(0)
    assert len(app.editor.changes) > 60 and pictures(app) != before
    if leave == "escape":
        press(app, pygame.K_ESCAPE)
    else:
        click(app, app.interface.editor_panel.cancel.rect.center)
    for _ in range(5):
        app.step(0)
    assert app.editor is None and app.state.world is world and data(world) == content
    assert app.state.statistics is statistics and app.state.fire is fire
    assert str(fire.simulation._random.bit_generator.state) == random_state
    assert pictures(app) == before and app.state.tool is INSPECT
    assert np.array_equal(app.renderer.painter.terrain, world.terrain)


def test_escape_during_a_stroke(app):
    app.select_editor_tool(GRASS)
    button(app, pygame.MOUSEBUTTONDOWN, place(app, (5, 30)))
    press(app, pygame.K_ESCAPE)
    move(app, place(app, (40, 30)), held=1)
    button(app, pygame.MOUSEBUTTONUP, place(app, (40, 30)))
    assert app.editor is None and app.state.selected is None and not app._dragging


def test_applying_takes_over_the_draft_without_generating(app, monkeypatch):
    monkeypatch.setattr(app_module, "generate_world", lambda *args: pytest.fail("the map was generated again"))
    monkeypatch.setattr(type(app), "_start_building", lambda *args: pytest.fail("the artwork was built again"))
    old, renderer, old_statistics = app.state.world, app.renderer, app.state.statistics
    app.state.fire.set_speed(4)
    stroke(app, GRASS, (3, 30), (56, 33))
    stroke(app, DENSE, (5, 3), (22, 3))
    draft, count = app.editor.draft, len(app.editor.changes)
    click(app, app.interface.editor_panel.apply.rect.center)
    world = app.state.world
    assert app.editor is None and app.state.tool is INSPECT and app.renderer is renderer and world is not old
    assert str(count) in app.status and np.array_equal(world.terrain, draft.terrain)
    assert np.array_equal(world.tree_count, draft.tree_count) and len(world.trees) == world.tree_count.sum()
    assert app.state.statistics == compute_statistics(world) != old_statistics
    assert (world.seed, world.name, world.houses, world.roads) == (old.seed, old.name, old.houses, old.roads)
    assert app.state.fire.speed == 4 and app.state.fire.paused and app.state.fire.simulation.tick == 0
    assert np.array_equal(app.state.fire.simulation.state, FireSimulation.for_world(world).state)


def test_painting_back_and_applying_changes_nothing(app):
    world, before = app.state.world, pictures(app)
    cells = cells_of(world, Terrain.DENSE_FOREST)[50:53]
    for tool in (GRASS, DENSE):
        app.select_editor_tool(tool)
        for cell in cells:
            click(app, place(app, cell))
    app.apply_edits()
    app.step(0)
    assert app.state.world is world and pictures(app) == before and "no changes" in app.status


def burn_down(app, cell, ticks=400):
    assert app.state.ignite(*cell)
    app.set_speed(8)
    app.toggle_simulation()
    while not app.state.fire.paused and app.state.fire.simulation.tick < ticks:
        app.step(0.1)
    app.results.close()


@pytest.mark.parametrize("reset", ["button", "R"])
def test_reset_fire_keeps_the_edits(app, reset):
    stroke(app, DENSE, (4, 31), (24, 31))
    stroke(app, GRASS, (6, 6), (20, 6))
    app.apply_edits()
    for _ in range(5):
        app.step(0)
    world, edited, statistics = app.state.world, pictures(app), app.state.statistics
    cell = next((x, 31) for x in range(4, 24) if world.terrain_at(x, 31) == Terrain.DENSE_FOREST)
    burn_down(app, cell)
    assert app.state.fire.simulation.state_at(*cell) == FireState.BURNED and pictures(app) != edited
    press(app, pygame.K_r) if reset == "R" else click(app, app.interface.reset_fire.rect.center)
    app.step(0)
    assert app.state.world is world and app.state.statistics == statistics
    assert app.state.fire.simulation.tick == 0 and pictures(app) == edited
    assert np.array_equal(app.state.fire.simulation.state, FireSimulation.for_world(world).state)


def test_the_reset_button_returns_to_the_generated_map(app):
    original, before = app.state.world, pictures(app)
    stroke(app, DENSE, (4, 31), (24, 31))
    stroke(app, GRASS, (6, 6), (50, 8))
    app.apply_edits()
    burn_down(app, next(cell for cell in cells_of(app.state.world, *FOREST_TYPES) if cell[1] > 30))
    click(app, app.interface.reset.rect.center)
    assert app.confirm.is_open and app.progress is None  # the edits are not saved
    click(app, app.confirm.accept.rect.center)
    assert app.progress and app.status == "Restoring map" and not app._fire_ready  # nothing else can happen until the map is restored
    load(app)
    assert data(app.state.world) == data(original) and app.state.statistics == compute_statistics(original)
    assert np.array_equal(app.renderer.painter.terrain, original.terrain) and not app.renderer.edited_cells
    after = pictures(app)
    for cell in LEVELS:
        difference = np.abs(np.frombuffer(after[cell], np.uint8).astype(int) - np.frombuffer(before[cell], np.uint8))
        assert difference.max() <= 10 and difference.mean() < 0.2


def test_a_second_session_builds_on_the_first(app):
    stroke(app, DENSE, (4, 31), (24, 31))
    app.apply_edits()
    first, before = app.state.world, pictures(app)
    press(app, pygame.K_e)
    stroke(app, GRASS, (4, 31), (24, 31))
    stroke(app, BUSHES, (4, 33), (24, 33))
    app.step(0)
    press(app, pygame.K_ESCAPE)
    app.step(0)
    assert app.state.world is first and pictures(app) == before
    press(app, pygame.K_e)
    stroke(app, BUSHES, (4, 31), (24, 31))
    app.apply_edits()
    assert app.state.world is not first
    assert np.count_nonzero(app.state.world.terrain[31, 4:25] == Terrain.BUSH) > 10


def test_no_ash_remains_when_a_fire_is_reset_for_editing(app):
    app.cancel_editing()
    healthy = pictures(app)
    burn_down(app, cells_of(app.state.world, *FOREST_TYPES)[200])
    for _ in range(100):
        app.step(0)
    assert pictures(app) != healthy
    app.edit_map()
    app.confirm.accept.on_click()
    cell = cells_of(app.state.world, Terrain.GRASS)[80]
    app.editor.tool = DENSE  # painted and applied before a single frame has been drawn
    app._begin_stroke(place(app, cell))
    app.apply_edits()
    app.step(0)
    after = np.frombuffer(pictures(app)[PX], np.uint8).reshape(-1, app.state.world.cols * PX, 3)
    before = np.frombuffer(healthy[PX], np.uint8).reshape(after.shape)
    y, x = np.nonzero((after != before).any(axis=2))
    assert len(x) and abs(x // PX - cell[0]).max() <= 2 and abs(y // PX - cell[1]).max() <= 2


# --- Fire on painted land ----------------------------------------------------------------------------------------

def test_fire_follows_the_painted_terrain(app):
    row, col = next((r, c) for r, c in np.argwhere(app.state.world.terrain == Terrain.GRASS).tolist() if 5 < r < 35 and 5 < c < 50)
    assert not app.state.can_ignite(col, row)
    app.select_editor_tool(DENSE)
    click(app, place(app, (col, row)))
    app.apply_edits()
    assert app.state.can_ignite(col, row) and app.renderer.effects.fuel[row, col] == 1.0
    reference = FireSimulation.for_world(app.state.world)
    reference.ignite(col, row)
    burn_down(app, (col, row), ticks=40)
    while reference.tick < app.state.fire.simulation.tick:
        reference.step()
    assert np.array_equal(app.state.fire.simulation.state, reference.state)
    assert app.state.fire.simulation.state_at(col, row) == FireState.BURNED


def test_painted_forest_turns_into_dead_trees(app):
    cell = next(c for c in cells_of(app.state.world, Terrain.GRASS) if 5 < c[0] < 50 and 5 < c[1] < 35)
    app.select_editor_tool(DENSE)
    click(app, place(app, cell))
    app.apply_edits()
    burn_down(app, cell)
    app.toggle_simulation() if not app.state.fire.paused else None
    landscape = app.renderer.landscape
    while landscape._waiting:
        app.step(0)
    block = cell[1] // 5, cell[0] // 5
    trees = [item for item in landscape._objects_in[block] if (item.col, item.row) == cell]
    assert 3 <= len(trees) <= 4 and all(tree.kind == "tree" and tree.burned for tree in trees)
    assert [landscape._pictures(tree)[0][0] for tree in trees] == [tree.burned for tree in trees]


def test_everything_is_prepared_for_the_fire_in_quiet_frames(app):
    stroke(app, SPARSE, (3, 20), (50, 25))
    app.apply_edits()
    assert app.renderer.landscape._outdated.any()
    for _ in range(600):
        app.step(1 / 60)
    assert not app.renderer.landscape._outdated.any() and not app.renderer.landscape._outdated_ruins


def test_unconfirmed_edits_never_reach_the_burned_picture(app):
    """Leaving the editor again while blocks are still waiting to be prepared."""
    stroke(app, DENSE, (4, 31), (24, 31))
    app.apply_edits()
    app.step(0)
    press(app, pygame.K_e)
    stroke(app, GRASS, (4, 31), (24, 31))
    waiting = app.renderer.landscape._outdated.copy()
    for _ in range(300):
        app.step(0)
    assert waiting.any() and np.array_equal(app.renderer.landscape._outdated, waiting)  # nothing prepared from the draft
    press(app, pygame.K_ESCAPE)
    for _ in range(300):
        app.step(0)
    landscape, world = app.renderer.landscape, app.state.world
    trees = {(o.x, o.y) for objects in landscape._objects_in.values() for o in objects if o.kind == "tree"}
    assert trees == {(tree.x, tree.y) for tree in world.trees}
