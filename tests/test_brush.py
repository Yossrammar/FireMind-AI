"""Brush sizes and the eraser of the map editor. Uses the running application of test_painting.py."""

import numpy as np
import pygame
import pytest
from test_painting import (BUSHES, DENSE, GRASS, READY, SPARSE, app, build, cells_of, click, data, edit,  # noqa: F401
                           finish_painting, load, move, paint, pictures, place, post, press, rgb, running_app, stroke, zoom)

from firemind import app as app_module
from firemind.editor import BRUSH_SIZES, EDITOR_TOOLS, ERASER, MapEditor, brush_shape, cells_between
from firemind.rendering.map_painter import PX
from firemind.simulation.engine import FireSimulation
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.planting import PAINTABLE, create_plants, find_open_land
from firemind.world.statistics import compute_statistics
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import props_by_cell

WATER, ROCK = EDITOR_TOOLS[4:6]


# --- Shape and size, without graphics ----------------------------------------------------------------------

@pytest.mark.parametrize("size, count", [(1, 1), (3, 5), (5, 21), (7, 37)])
def test_brushes_are_round(size, count):
    shape = set(brush_shape(size))
    assert BRUSH_SIZES == (1, 3, 5, 7) and len(shape) == count
    assert max(dx for dx, _ in shape) - min(dx for dx, _ in shape) + 1 == size  # the diameter
    assert shape == {(dy, dx) for dx, dy in shape} == {(-dx, dy) for dx, dy in shape}
    radius = size // 2
    assert size == 1 or (radius, radius) not in shape  # no square
    assert all(np.hypot(dx, dy) < radius + 0.5 for dx, dy in shape)


@pytest.mark.parametrize("size", BRUSH_SIZES)
def test_brush_is_cut_off_at_the_border_of_the_map(one_world, size):
    editor = MapEditor(one_world)
    editor.brush_size = size
    editor.tool = GRASS
    cols, rows = one_world.cols, one_world.rows
    for centre in [(0, 0), (cols - 1, 0), (0, rows - 1), (cols - 1, rows - 1), (-1, 5), (cols + 1, 5), (10, -3), (-30, -30)]:
        cells = editor.cells_under_brush(*centre)
        expected = {(centre[0] + dx, centre[1] + dy) for dx, dy in brush_shape(size)}
        assert set(cells) == {(x, y) for x, y in expected if 0 <= x < cols and 0 <= y < rows}
        editor.paint(cells)
    assert all(one_world.in_bounds(*cell) for cell in editor.changes)


def test_brush_size_moves_through_the_four_sizes(one_world):
    editor = MapEditor(one_world)
    sizes = [editor.brush_size]
    for step in (-1, 1, 1, 1, 1, -1):
        editor.change_brush_size(step)
        sizes.append(editor.brush_size)
    assert sizes == [1, 1, 3, 5, 7, 7, 5]


@pytest.mark.parametrize("settings", [{}, {"rivers": 2, "roads": 3, "villages": 2}, {"roads": 0}])
def test_open_land_needs_no_check_for_room(settings):
    """The shortcut for land far away from roads, water and houses never changes the result."""
    world = generate_world(12, MapConfig(**settings))
    is_open, cells = find_open_land(world), cells_of(world, *PAINTABLE)
    assert np.count_nonzero(is_open) > 500
    for col, row in (cell for cell in cells if is_open[cell[1], cell[0]]):
        for terrain in (Terrain.DENSE_FOREST, Terrain.BUSH):
            assert create_plants(world, col, row, terrain, True) == create_plants(world, col, row, terrain)


# --- Eraser, without graphics -------------------------------------------------------------------------------

def test_eraser_restores_the_exact_state_from_the_beginning(one_world):
    editor, cells = MapEditor(one_world), cells_of(one_world, *PAINTABLE)[200:320]
    for i, tool in enumerate((*READY, BUSHES)):  # painted over several times
        paint(editor, tool, cells[i * 10:])
    changed = set(editor.changes)
    restored = paint(editor, ERASER, cells[:60])
    original = props_by_cell(one_world)
    assert set(restored) == changed & set(cells[:60]) and set(editor.changes) == changed - set(cells[:60])
    for cell, (terrain, plants) in restored.items():
        assert terrain == one_world.terrain_at(*cell) and plants == original.get(cell, ())
    assert paint(editor, ERASER, cells[:60]) == {}  # nothing left to erase there
    paint(editor, ERASER, cells)
    assert not editor.has_changes and data(editor.edited_map()) == data(one_world)
    for name in ("terrain", "vegetation", "plantable", "tree_count"):
        assert np.array_equal(getattr(editor.draft, name), getattr(one_world, name))


def test_eraser_goes_back_to_the_session_and_not_to_the_generated_map(one_world):
    first, cells = MapEditor(one_world), cells_of(one_world, Terrain.DENSE_FOREST)[:30]
    paint(first, BUSHES, cells)
    second = MapEditor(first.edited_map())
    paint(second, GRASS, cells)
    paint(second, ERASER, cells)
    assert not second.has_changes and data(second.edited_map()) == data(first.edited_map())
    assert all(second.draft.terrain_at(*cell) == Terrain.BUSH for cell in cells)


def test_the_counter_is_the_number_of_different_cells(one_world):
    editor, rng = MapEditor(one_world), np.random.default_rng(5)
    for _ in range(150):
        editor.tool = (*READY, ERASER, ERASER)[int(rng.integers(6))]
        editor.brush_size = int(rng.choice(BRUSH_SIZES))
        editor.paint(editor.cells_under_brush(int(rng.integers(25)), int(rng.integers(25))))
        assert len(editor.changes) == np.count_nonzero(editor.draft.terrain != one_world.terrain)
    assert len(editor.changes) > 50
    world = editor.edited_map()
    assert len(world.trees) == world.tree_count.sum() == compute_statistics(world).trees


@pytest.mark.parametrize("size", BRUSH_SIZES)
def test_protected_cells_are_skipped_one_by_one(one_world, size):
    editor = MapEditor(one_world)
    editor.brush_size = size
    protected = ~np.isin(one_world.terrain, PAINTABLE)
    for col, row in cells_of(one_world, Terrain.ROAD, Terrain.BRIDGE, Terrain.BUILDING):
        for tool in (GRASS, DENSE, ERASER, GRASS):
            editor.tool = tool
            brush = editor.cells_under_brush(col, row)
            editor.paint(brush)
            if tool is GRASS:
                assert all(editor.draft.terrain_at(*c) == Terrain.GRASS for c in brush if not protected[c[1], c[0]])
    assert np.array_equal(editor.draft.terrain[protected], one_world.terrain[protected])
    assert editor.has_changes == (size > 1)
    world = editor.edited_map()
    assert world.houses is one_world.houses


# --- Controls ---------------------------------------------------------------------------------------------------

def key(app, code, text=""):
    post(app, pygame.KEYDOWN, key=code, unicode=text, mod=0, scancode=0)


def test_keys_and_buttons_choose_the_size(app):
    editor, brush = app.editor, app.interface.editor_panel.brush
    assert editor.brush_size == 1
    for expected in (3, 5, 7, 7):
        key(app, pygame.K_RIGHTBRACKET, "]")
        assert editor.brush_size == expected == brush.read()
    for expected in (5, 3, 1, 1):
        key(app, pygame.K_LEFTBRACKET, "[")
        assert editor.brush_size == expected
    key(app, pygame.K_9, "]")  # German keyboard: Alt Gr + 9
    assert editor.brush_size == 3
    for i, size in enumerate(BRUSH_SIZES):
        click(app, brush._segment(i).center)
        assert editor.brush_size == size
    assert not editor.has_changes and editor.tool is DENSE
    press(app, pygame.K_ESCAPE)
    key(app, pygame.K_RIGHTBRACKET, "]")  # without the editor the keys have no effect
    press(app, pygame.K_e)
    assert app.editor.brush_size == 1


def spy_on_previews(app, monkeypatch) -> tuple[dict, list]:
    changing, protected = {}, []
    art = app_module.editor_art(app.state.world.config.environment)

    def remember(target, kind):
        return lambda screen, camera, cells: (target.clear(), kind(target, cells))

    monkeypatch.setattr(art, "draw_preview", remember(changing, dict.update))
    monkeypatch.setattr(app_module, "draw_protected", remember(protected, list.extend))
    return changing, protected


@pytest.mark.parametrize("size", BRUSH_SIZES)
def test_preview_shows_exactly_what_a_click_changes(app, size, monkeypatch):
    changing, protected = spy_on_previews(app, monkeypatch)
    app.set_brush_size(size)
    rng, world, seen = np.random.default_rng(size), app.state.world, 0
    for i in range(40):
        app.select_editor_tool((*READY, ERASER)[i % 5])
        cell = int(rng.integers(20, 40)), int(rng.integers(10, 30))  # around road, river, bridge and village
        for _ in range(12):
            app.step(0)  # nothing of the last click is waiting any more
        move(app, place(app, cell))
        preview, marked, before = dict(changing), set(protected), app.editor.draft.terrain.copy()
        brush = set(app.editor.cells_under_brush(*cell))
        assert marked == {c for c in brush if world.terrain_at(*c) not in PAINTABLE}
        assert app.cursor == ("invalid" if marked == brush else "crosshair")
        click(app, place(app, cell))
        after = app.editor.draft.terrain
        assert {(x, y): after[y, x] for y, x in np.argwhere(after != before).tolist()} == preview
        seen += len(preview)
    assert seen > 10 * size


@pytest.mark.parametrize("size", BRUSH_SIZES)
@pytest.mark.parametrize("scale, cell", [(0, (20, 30)), (33, (30, 30)), (80, (24, 31)), (40, (0, 39))])
def test_preview_follows_zoom_and_camera(app, size, scale, cell):
    app.set_brush_size(size)
    app.select_editor_tool(GRASS)
    zoom(app, scale, cell)

    def picture(position):
        app.mouse, app.time, app._message_time = position, 0.0, 0.0
        app.step(0)
        app.time = 0.0
        app.render()
        view = app.interface.layout.viewport
        return pygame.surfarray.array3d(app.screen)[view.left:view.right, view.top:view.bottom].astype(int)

    for shift in (0, 60):
        app.camera.pan(shift, 0)
        x, y = np.nonzero((picture(place(app, cell)) != picture((-1, -1))).any(axis=2))
        view, cells = app.interface.layout.viewport, app.editor.cells_under_brush(*cell)
        left, top = app.camera.world_to_screen(min(c[0] for c in cells), min(c[1] for c in cells))
        right, bottom = app.camera.world_to_screen(max(c[0] for c in cells) + 1, max(c[1] for c in cells) + 1)
        left, right = max(left, view.left), min(right, view.right)
        top, bottom = max(top, view.top), min(bottom, view.bottom)
        assert abs(x.min() + view.left - left) <= 4 and abs(x.max() + view.left + 1 - right) <= 4
        assert abs(y.min() + view.top - top) <= 4 and abs(y.max() + view.top + 1 - bottom) <= 4


def test_brush_can_reach_into_the_map_from_outside(app):
    zoom(app, 30, (0, 32))
    app.set_brush_size(7)
    app.select_editor_tool(GRASS)
    x, y = app.camera.world_to_screen(-0.4, 32.5)
    assert app.interface.layout.viewport.collidepoint((x, y))
    move(app, (round(x), round(y)))
    assert app.hovered_cell is None and len(app.brush_cells) == 15  # the part of the circle that lies on the map
    click(app, (round(x), round(y)))
    app.set_brush_size(1)
    app.step(0)
    assert app.brush_cells == []
    assert set(app.editor.changes) <= {(col, row) for col in range(3) for row in range(29, 36)}


# --- Strokes ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", BRUSH_SIZES)
def test_quick_strokes_have_no_gaps(app, size):
    app.set_brush_size(size)
    points = (4, 34), (50, 30), (52, 6), (20, 35)
    expected = set()
    for start, end in zip(points, points[1:]):
        for centre in cells_between(*(app.camera.screen_to_world(*place(app, cell)) for cell in (start, end))):
            expected.update(app.editor.cells_under_brush(*centre))
    stroke(app, GRASS, *points)
    world, draft = app.state.world, app.editor.draft
    assert set(app.editor.changes) == {c for c in expected if world.terrain_at(*c) in PAINTABLE and world.terrain_at(*c) != Terrain.GRASS}
    stroke(app, SPARSE, *points)
    assert all(draft.terrain_at(*c) == Terrain.SPARSE_FOREST for c in expected if world.terrain_at(*c) in PAINTABLE)
    stroke(app, ERASER, *points)
    assert not app.editor.has_changes and np.array_equal(draft.terrain, world.terrain)


@pytest.mark.parametrize("size", BRUSH_SIZES)
def test_erasing_everything_restores_every_pixel(app, size):
    before = pictures(app)
    app.set_brush_size(size)
    for tool in READY:
        stroke(app, tool, (6, 32), (45, 31))
        for _ in range(3):
            app.step(0)
    assert app.editor.has_changes and pictures(app) != before
    stroke(app, ERASER, (6, 32), (45, 31))
    assert not app.editor.has_changes
    for _ in range(200):
        app.step(0)
    assert not app.renderer._outdated.any() and not app.renderer.pending_cells()
    assert pictures(app) == before  # in all sizes
    world = app.state.world
    app.apply_edits()
    assert app.state.world is world and "no changes" in app.status


def test_a_partly_erased_map_looks_as_if_the_rest_had_been_painted_alone():
    world = generate_world(8, MapConfig(size=MapSize.SMALL))
    images = []
    for with_eraser in (True, False):
        renderer, editor = build(world), MapEditor(world)
        for tool, y in ((GRASS, 8), (DENSE, 16), (BUSHES, 22)):
            columns = range(3, 37) if with_eraser else range(3, 20)
            edit(renderer, editor, tool, [(x, y + dy) for x in columns for dy in range(4)])
            finish_painting(renderer)
        if with_eraser:
            editor.tool = ERASER
            for cell, content in editor.paint([(x, y) for x in range(20, 40) for y in range(30)]).items():
                renderer.edit_cell(cell, *content, is_original=True)
        finish_painting(renderer)
        images.append(rgb(renderer.levels[PX]))
    assert np.abs(images[0] - images[1]).max() <= 3
    assert np.array_equal(images[0][23 * PX:], images[1][23 * PX:])  # nothing was painted there again, only copied


def test_large_strokes_are_visible_at_once_and_painted_step_by_step(app, monkeypatch):
    changing, _ = spy_on_previews(app, monkeypatch)
    app.set_brush_size(7)
    stroke(app, GRASS, (6, 32), (50, 31))
    waiting = set(app.renderer.pending_cells())
    assert len(waiting) > 30 and waiting <= set(changing)  # the preview stands in for them
    for _ in range(300):
        app.step(0)
        now = set(app.renderer.pending_cells())
        assert now <= waiting
        waiting = now
    assert not waiting


# --- Leaving the editor and burning ----------------------------------------------------------------------------------

def test_cancel_after_painting_and_erasing(app):
    world, fire, before = app.state.world, app.state.fire, pictures(app)
    random_state = str(fire.simulation._random.bit_generator.state)
    app.set_brush_size(7)
    stroke(app, DENSE, (5, 30), (50, 32))
    stroke(app, ERASER, (20, 30), (30, 31))
    app.step(0)
    press(app, pygame.K_ESCAPE)
    app.step(0)
    assert app.editor is None and app.state.world is world and app.state.fire is fire and pictures(app) == before
    assert str(fire.simulation._random.bit_generator.state) == random_state
    assert not app.renderer._edited.any() and not app.renderer._outdated.any()


def test_apply_reset_fire_and_reset_map_with_a_large_brush(app):
    original = app.state.world
    app.set_brush_size(5)
    stroke(app, DENSE, (5, 30), (50, 32))
    stroke(app, ERASER, (30, 31), (50, 32))
    changes = dict(app.editor.changes)
    app.apply_edits()
    app.step(0)
    world, edited = app.state.world, pictures(app)
    assert str(len(changes)) in app.status and app.state.statistics == compute_statistics(world) != compute_statistics(original)
    different = {(col, row) for row, col in np.argwhere(world.terrain != original.terrain).tolist()}
    assert different == set(changes) and app.renderer.edited_cells == different

    cell = next(c for c in changes if world.terrain_at(*c) in FOREST_TYPES)
    reference = FireSimulation.for_world(world)
    reference.ignite(*cell)
    assert app.state.ignite(*cell)
    app.set_speed(8)
    app.toggle_simulation()
    for _ in range(10):
        app.step(0.1)
    while reference.tick < app.state.fire.simulation.tick:
        reference.step()
    assert reference.tick > 10 and np.array_equal(reference.state, app.state.fire.simulation.state)
    press(app, pygame.K_r)
    app.step(0)
    assert app.state.world is world and pictures(app) == edited
    app.reset_map()
    load(app)
    assert data(app.state.world) == data(original) and not app.renderer.edited_cells
