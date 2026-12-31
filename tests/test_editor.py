"""Editor Mode: entering, choosing tools, previewing and leaving without any effect on the map."""

import subprocess
import sys

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.config import MIN_WINDOW, PRIMARY
from firemind.editor import EDITOR_TOOLS, ERASER, MapEditor
from firemind.rendering.editor_art import editor_art
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.simulation.runner import SimulationStatus
from firemind.tools import IGNITE, INSPECT
from firemind.ui import editor_panel as panel_module
from firemind.ui import interface as interface_module
from firemind.ui.theme import font
from firemind.world.environment import Environment
from firemind.world.map_config import MAX_NAME_LENGTH
from firemind.world.sample import SAMPLES, create_sample
from firemind.world.terrain import FOREST_TYPES, Terrain

WINDOWS = (MIN_WINDOW, (1366, 768), (1600, 900), (1920, 1080), (2560, 1440))


# --- State, without graphics ------------------------------------------------------------------------

def test_palette_contains_the_eight_tools_in_order():
    assert [tool.label for tool in EDITOR_TOOLS] == ["Dense forest", "Sparse forest", "Bushes", "Grassland", "Water",
                                                     "Rocks", "Building", "Eraser"]
    assert all(tool.description for tool in EDITOR_TOOLS)


def test_draft_is_independent_of_the_original(one_world):
    editor = MapEditor(one_world)
    grids = ("terrain", "vegetation", "plantable", "tree_count")
    before = [getattr(one_world, name).copy() for name in grids]
    assert editor.tool is EDITOR_TOOLS[0] and editor.original is one_world and not editor.has_changes
    for name in grids:
        assert not np.shares_memory(getattr(editor.draft, name), getattr(one_world, name))
        getattr(editor.draft, name)[:] = 1
    assert all(np.array_equal(getattr(one_world, name), grid) for name, grid in zip(grids, before))


def test_brush_covers_whole_cells_inside_the_map(one_world):
    editor = MapEditor(one_world)
    assert editor.cells_under_brush(5, 7) == [(5, 7)]
    editor.brush_size = 3
    assert sorted(editor.cells_under_brush(5, 7)) == [(4, 7), (5, 6), (5, 7), (5, 8), (6, 7)]
    assert sorted(editor.cells_under_brush(0, 0)) == [(0, 0), (0, 1), (1, 0)]
    corner = one_world.cols - 1, one_world.rows - 1
    assert len(editor.cells_under_brush(*corner)) == 3


def test_editor_state_does_not_need_pygame():
    code = "import sys, firemind.editor, firemind.world.sample; sys.exit('pygame' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.parametrize("environment", Environment)
def test_sample_world_shows_every_terrain(environment):
    sample = create_sample(environment)
    water = sample.rivers[0].signed_distance(3.5, (SAMPLES.index(Terrain.WATER) + 0.5) * 4)
    assert water > 0.5 and len(sample.houses) == 1
    assert set(np.unique(sample.terrain)) == set(SAMPLES)
    assert sample.trees and sample.bushes and sample.rocks


# --- Application ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def running_app():
    application = App(seed=8)
    for _ in range(100):
        application.step(1 / 60)
        if application.progress is None:
            break
    yield application
    pygame.quit()


@pytest.fixture
def app(running_app):
    for dialog in running_app._dialogs:
        dialog.close()
    running_app.cancel_editing()
    running_app.reset_fire()
    running_app.set_speed(1)
    running_app.state.select(None)
    running_app.state.show_grid = False
    fit(running_app)
    move(running_app, (-1, -1))
    return running_app


def fit(app):
    app.camera.fit(animate=False)
    app.step(0)


def post(app, kind, **values):
    pygame.event.post(pygame.event.Event(kind, **values))
    app.step(0)


def press(app, key):
    post(app, pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0)


def move(app, position):
    post(app, pygame.MOUSEMOTION, pos=position, rel=(0, 0), buttons=(0, 0, 0))


def click(app, position):
    post(app, pygame.MOUSEBUTTONDOWN, pos=position, button=1)
    post(app, pygame.MOUSEBUTTONUP, pos=position, button=1)


def place(app, cell):
    return tuple(round(v) for v in app.camera.world_to_screen(cell[0] + 0.5, cell[1] + 0.5))


def forest(app, number=0):
    row, col = np.argwhere(np.isin(app.state.world.terrain, FOREST_TYPES))[number]
    return int(col), int(row)


def snapshot(app) -> tuple:
    world, fire = app.state.world, app.state.fire
    return (id(world), world.seed, world.terrain.tobytes(), world.tree_count.tobytes(), world.trees, world.houses,
            app.state.statistics, fire.speed, fire.paused, fire.simulation.tick, fire.simulation.state.tobytes(),
            str(fire.simulation._random.bit_generator.state))


def picture(app) -> np.ndarray:
    """The whole window with everything that depends on time at a fixed value."""
    app.time = app._message_time = 0.0
    app.mouse = (-1, -1)
    app.renderer._map_replaced = True  # scale the whole view, so that only the content of the map matters
    for _ in range(10):
        app.interface.update(1, app.mouse)  # finish all hover animations
    app.render()
    return pygame.surfarray.array3d(app.screen)


@pytest.mark.parametrize("enter", ["button", "E"])
@pytest.mark.parametrize("leave", ["apply", "cancel", "escape"])
def test_visiting_the_editor_changes_nothing(app, enter, leave):
    app.state.select((7, 7))
    app.set_speed(4)
    before, pixels, renderer = snapshot(app), picture(app), app.renderer
    click(app, app.interface.edit_map.rect.center) if enter == "button" else press(app, pygame.K_e)
    assert app.editor and app.status == "Editor Mode: Dense forest"
    for card in app.interface.editor_panel.cards:
        click(app, card.rect.center)
        move(app, place(app, forest(app)))
    assert snapshot(app) == before and not np.array_equal(picture(app), pixels)
    panel = app.interface.editor_panel
    if leave == "escape":
        press(app, pygame.K_ESCAPE)
    else:
        click(app, (panel.apply if leave == "apply" else panel.cancel).rect.center)
    assert app.editor is None and app.state.tool is INSPECT and app.renderer is renderer
    assert snapshot(app) == before and app.state.selected == (7, 7)
    assert app.interface.active_widgets == app.interface.widgets
    app.step(0)
    assert np.array_equal(picture(app), pixels)  # not a single pixel differs


def test_the_fire_is_the_same_after_visiting_the_editor(app):
    reference = FireSimulation.for_world(app.state.world)
    reference.ignite(*forest(app))
    press(app, pygame.K_e)
    press(app, pygame.K_ESCAPE)
    press(app, pygame.K_f)
    click(app, place(app, forest(app)))
    app.set_speed(8)
    press(app, pygame.K_SPACE)
    for _ in range(15):
        app.step(0.1)
    fire = app.state.fire.simulation
    assert fire.tick == 60
    while reference.tick < fire.tick:
        reference.step()
    assert np.array_equal(reference.state, fire.state) and np.array_equal(reference.damage.heat, fire.damage.heat)


# --- Entering with a fire --------------------------------------------------------------------------------

def start(app, situation):
    if situation != "running without fire":
        assert app.state.ignite(*forest(app))
    if situation == "paused":
        press(app, pygame.K_n)
    elif situation.startswith("running"):
        press(app, pygame.K_SPACE)
    elif situation == "burned out":
        app.set_speed(8)
        press(app, pygame.K_SPACE)
        while not app.state.fire.paused:
            app.step(0.1)
        assert app.state.fire.status is SimulationStatus.EXTINGUISHED and app.results.is_open
        press(app, pygame.K_ESCAPE)
        assert not app.results.is_open


@pytest.mark.parametrize("situation", ["ignited", "paused", "running", "running without fire", "burned out"])
def test_a_fire_is_never_reset_without_asking(app, situation):
    start(app, situation)
    before = snapshot(app)
    press(app, pygame.K_e)
    assert app.confirm.is_open and app.editor is None
    app.step(1.0)
    assert snapshot(app) == before  # the simulation waits behind the question
    for key in (pygame.K_SPACE, pygame.K_n, pygame.K_r, pygame.K_f, pygame.K_d):
        press(app, key)
    click(app, place(app, forest(app, 5)))
    assert snapshot(app) == before and app.confirm.is_open

    click(app, app.confirm.cancel.rect.center)
    assert not app.confirm.is_open and app.editor is None and snapshot(app) == before
    press(app, pygame.K_e)
    press(app, pygame.K_ESCAPE)
    assert not app.confirm.is_open and app.editor is None and snapshot(app) == before

    click(app, app.interface.edit_map.rect.center)
    click(app, app.confirm.accept.rect.center)
    fire = app.state.fire
    assert app.editor and not app.confirm.is_open
    assert fire.simulation.tick == 0 and fire.paused and not fire.simulation.is_active
    assert not np.isin(fire.simulation.state, (FireState.BURNED, FireState.BURNING)).any()


def test_flames_and_ash_disappear_with_reset_and_edit(app):
    clean = picture(app)
    start(app, "burned out")
    app.state.ignite(*forest(app, -1))
    press(app, pygame.K_e)
    press(app, pygame.K_RETURN)
    assert app.editor
    app.step(0)
    assert not app.renderer.effects.flame.any()
    press(app, pygame.K_ESCAPE)
    app.set_speed(1)
    app.step(0)
    assert np.array_equal(picture(app), clean)


# --- Inside the editor --------------------------------------------------------------------------------------

@pytest.fixture
def editing(app):
    press(app, pygame.K_e)
    assert app.editor
    return app


def test_simulation_and_ignition_are_disabled(editing):
    app, ui, before = editing, editing.interface, snapshot(editing)
    for key in (pygame.K_SPACE, pygame.K_n, pygame.K_r, pygame.K_i, pygame.K_f, pygame.K_m, pygame.K_d, pygame.K_e):
        press(app, key)
        assert app.editor and app.state.tool is INSPECT and not app.dialog.is_open and app.progress is None
    disabled = [*ui.simulation_widgets, *ui.tools, ui.new_map, ui.random_map, ui.reset, ui.edit_map]
    for widget in disabled:
        assert not widget.enabled
        click(app, widget.rect.center)
    app.select_tool(IGNITE)
    app.step(1.0)
    assert app.editor and app.state.tool is INSPECT and snapshot(app) == before


def test_clicks_on_the_map_never_ignite_or_select(editing):
    app, before = editing, snapshot(editing)
    view, rng = app.interface.layout.viewport, np.random.default_rng(2)
    for tool in EDITOR_TOOLS:
        app.select_editor_tool(tool)
        for _ in range(15):
            click(app, (int(rng.integers(view.left, view.right)), int(rng.integers(view.top, view.bottom))))
        click(app, place(app, forest(app)))
    assert snapshot(app) == before and app.state.selected is None  # painting only changes the draft


def test_cards_select_tools_and_the_active_one_is_highlighted(editing):
    app, panel = editing, editing.interface.editor_panel
    assert app.editor.tool is EDITOR_TOOLS[0]
    for card in reversed(panel.cards):
        click(app, card.rect.center)
        move(app, (-1, -1))
        app.step(1)
        assert app.editor.tool is card.tool and app.status == f"Editor Mode: {card.tool.label}"
        framed = [tuple(app.screen.get_at((c.rect.centerx, c.rect.top)))[:3] == PRIMARY for c in panel.cards]
        assert framed == [c is card for c in panel.cards]


def test_choice_starts_with_dense_forest_every_time(editing):
    editing.select_editor_tool(ERASER)
    press(editing, pygame.K_ESCAPE)
    press(editing, pygame.K_e)
    assert editing.editor.tool is EDITOR_TOOLS[0]


@pytest.mark.parametrize("button", [2, 3])
def test_camera_and_grid_work_in_the_editor(editing, button):
    app, camera, view = editing, editing.camera, editing.interface.layout.viewport
    move(app, view.center)
    start_scale = camera.scale
    post(app, pygame.MOUSEWHEEL, x=0, y=4, precise_x=0.0, precise_y=4.0)
    for _ in range(100):
        camera.update(1 / 60)
    assert camera.scale > start_scale
    x = camera.x
    post(app, pygame.MOUSEBUTTONDOWN, pos=view.center, button=button)
    post(app, pygame.MOUSEMOTION, pos=(view.centerx + 50, view.centery), rel=(50, 0), buttons=(0, button == 2, button == 3))
    assert camera.x < x and app.cursor == "drag"
    post(app, pygame.MOUSEBUTTONUP, pos=(view.centerx + 50, view.centery), button=button)
    assert app.cursor in ("crosshair", "invalid") and not app.editor.has_changes
    press(app, pygame.K_g)
    assert app.state.show_grid
    click(app, app.interface.fit.rect.center)
    for _ in range(200):
        camera.update(1 / 60)
    assert camera.scale == pytest.approx(camera.min_scale) and app.editor


def test_fullscreen_and_resizing_keep_the_editor_open(editing):
    app = editing
    app.select_editor_tool(ERASER)
    press(app, pygame.K_F11)
    assert app.is_fullscreen and app.editor.tool is ERASER
    click(app, app.interface.editor_panel.cards[4].rect.center)
    assert app.editor.tool.terrain == Terrain.WATER
    press(app, pygame.K_ESCAPE)
    assert app.editor is None and app.is_fullscreen  # first the editor, then fullscreen
    press(app, pygame.K_ESCAPE)
    assert not app.is_fullscreen
    press(app, pygame.K_e)
    window = app.window_size
    for size in WINDOWS:
        app.window_size = size
        app._open_window()
        app._apply_size()
        app.step(0)
        assert app.editor and app.camera.viewport == tuple(app.interface.layout.viewport)
    app.window_size = window
    app._open_window()
    app._apply_size()


# --- Preview -------------------------------------------------------------------------------------------------

def changed_area(app, before) -> pygame.Rect:
    app.time = 0.0
    app.render()
    view = app.interface.layout.viewport
    different = (pygame.surfarray.array3d(app.screen) != before).any(axis=2)[view.left:view.right, view.top:view.bottom]
    x, y = np.nonzero(different)
    return pygame.Rect(view.left + x.min(), view.top + y.min(), np.ptp(x) + 1, np.ptp(y) + 1) if len(x) else pygame.Rect(0, 0, 0, 0)


@pytest.mark.parametrize("scale", [None, 24, 60, 96])
@pytest.mark.parametrize("cell", [(0, 0), (59, 39), (59, 0), (20, 30)])
def test_preview_covers_exactly_the_cell_at_every_zoom(editing, scale, cell):
    app = editing
    if scale:
        app.camera.scale = app.camera._target_scale = scale
        app.camera._target_centre, app.camera.x, app.camera.y = None, cell[0] + 0.5, cell[1] + 0.5
        app.camera._clamp()
        app.step(0)
    app.mouse = (-1, -1)
    app.time = 0.0
    app.step(0)
    app.time = 0.0
    app.render()
    empty = pygame.surfarray.array3d(app.screen)
    move(app, place(app, cell))
    assert app.hovered_cell == cell
    area, (x, y) = changed_area(app, empty), app.camera.world_to_screen(*cell)
    expected = pygame.Rect(round(x), round(y), round(app.camera.scale), round(app.camera.scale))
    assert expected.inflate(8, 8).contains(area) and area.width >= expected.width * 0.8


def test_preview_shows_the_chosen_terrain(editing):
    app, cell, pictures = editing, forest(editing, 40), set()
    move(app, place(app, cell))
    for tool in EDITOR_TOOLS:
        app.select_editor_tool(tool)
        app.time = 0.0
        app.render()
        area = pygame.Rect(0, 0, 14, 14)
        area.center = place(app, cell)
        pictures.add(pygame.image.tobytes(app.screen.subsurface(area), "RGB"))
    # The eraser has only an outline, just like the terrain that the cell already has.
    assert len(pictures) == len(EDITOR_TOOLS) - 1


def test_no_preview_outside_the_map_while_dragging_or_behind_panels(editing, monkeypatch):
    app, drawn = editing, []
    art = editor_art(app.state.world.config.environment)
    monkeypatch.setattr(art, "draw_preview", lambda screen, camera, cells: cells and drawn.append(list(cells)))
    ui = app.interface
    for position in (ui.layout.viewport.move(3, 3).topleft, ui.layout.right.center, ui.play.rect.center, (-1, -1)):
        move(app, position)
        assert drawn == []
    row, col = np.argwhere(app.state.world.terrain == Terrain.GRASS)[50].tolist()
    x, y = place(app, (col, row))
    move(app, (x, y))
    assert drawn == [[(col, row)]]
    post(app, pygame.MOUSEBUTTONDOWN, pos=(x, y), button=3)
    drawn.clear()
    post(app, pygame.MOUSEMOTION, pos=(x + 20, y), rel=(20, 0), buttons=(0, 0, 1))
    assert drawn == []
    post(app, pygame.MOUSEBUTTONUP, pos=(x + 20, y), button=3)


# --- Layout ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", WINDOWS)
def test_nothing_overlaps_or_is_cut_off(editing, size, monkeypatch):
    app, ui, panel = editing, editing.interface, editing.interface.editor_panel
    normal_view = ui.layout.viewport.copy()
    ui.resize(*size)
    right = ui.layout.right
    boxes = [panel.palette_box, panel.brush_box, panel.details_box, panel.apply.rect, panel.cancel.rect]
    assert panel.brush_box.contains(panel.brush.rect)
    for i, box in enumerate(boxes):
        assert right.contains(box) and box.collidelist(boxes[i + 1:]) == -1
    widgets = [widget.rect for widget in ui.active_widgets]
    for i, rect in enumerate(widgets):
        assert rect.collidelist(widgets[i + 1:]) == -1
    for card in panel.cards:
        assert panel.palette_box.contains(card.rect)
        assert font(13, "semibold").size(card.tool.label)[0] <= card.rect.width - 6
    assert font(14, "semibold").size("Apply Changes")[0] < panel.apply.rect.width - 10

    ends = []
    original = panel_module.draw_paragraph
    monkeypatch.setattr(panel_module, "draw_paragraph", lambda *args: ends.append(original(*args)))
    screen = pygame.Surface(size)
    for tool in EDITOR_TOOLS:
        app.editor.tool = tool
        panel.draw(screen)
    assert max(ends) <= panel.details_box.bottom - 26  # above the note
    app._apply_size()
    assert ui.layout.viewport == normal_view


def test_indicator_fits_beside_the_longest_name(editing, monkeypatch):
    from dataclasses import replace
    app, ui, boxes = editing, editing.interface, []
    monkeypatch.setattr(app.state, "world", replace(app.state.world, name="W" * MAX_NAME_LENGTH))
    original = interface_module.draw_box
    monkeypatch.setattr(interface_module, "draw_box", lambda surface, rect, *args: (boxes.append(pygame.Rect(rect)),
                                                                                    original(surface, rect, *args)))
    ui.resize(*MIN_WINDOW)
    ui._draw_top_bar(pygame.Surface(MIN_WINDOW))
    assert len(boxes) == 1 and boxes[0].right < ui.edit_map.rect.left and ui.layout.top.contains(boxes[0])
    app._apply_size()


def test_pictures_come_from_the_artwork_of_the_environment():
    pygame.display.init()
    pygame.display.set_mode((50, 50))
    pictures = set()
    for environment in (Environment.MIXED, Environment.DRY):
        for terrain in SAMPLES:
            image = editor_art(environment).picture(terrain, (96, 54))
            assert image.get_size() == (96, 54) and image.get_at((0, 0)).a == 0  # rounded corner
            pictures.add(pygame.image.tobytes(image, "RGBA"))
    assert len(pictures) == 2 * len(SAMPLES)
