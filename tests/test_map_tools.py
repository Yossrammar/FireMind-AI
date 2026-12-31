"""Map tools: Inspect only looks, Ignite only ignites."""

import subprocess
import sys

import numpy as np
import pygame
import pytest

from firemind.app import CURSORS, App
from firemind.config import FIRE, MIN_WINDOW, PRIMARY
from firemind.simulation.fire_state import FireState
from firemind.state import AppState
from firemind.tools import FIREBREAK, IGNITE, INSPECT, RESTORE, TOOLS
from firemind.world.map_config import MapConfig
from firemind.world.terrain import FOREST_TYPES, TERRAIN_INFO, Terrain


@pytest.fixture(scope="module")
def running_app():
    application = App(seed=8)
    finish(application)
    assert application.state.tool is INSPECT  # the tool at the start of the program
    yield application
    pygame.quit()


@pytest.fixture
def app(running_app):
    for dialog in running_app._dialogs:
        dialog.close()
    running_app.camera.fit(animate=False)
    running_app.reset_fire()
    running_app.state.select(None)
    running_app.select_tool(INSPECT)
    move(running_app, (-1, -1))
    return running_app


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def post(app, kind, **values):
    pygame.event.post(pygame.event.Event(kind, **values))
    app.step(0)


def press(app, key):
    post(app, pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0)


def move(app, position, buttons=(0, 0, 0)):
    post(app, pygame.MOUSEMOTION, pos=position, rel=(0, 0), buttons=buttons)


def click(app, position):
    post(app, pygame.MOUSEBUTTONDOWN, pos=position, button=1)
    post(app, pygame.MOUSEBUTTONUP, pos=position, button=1)


def cells_of(app, *terrains) -> list[tuple[int, int]]:
    return [(int(c), int(r)) for r, c in np.argwhere(np.isin(app.state.world.terrain, terrains))]


def cell_of(app, *terrains) -> tuple[int, int]:
    cells = cells_of(app, *terrains)
    return cells[len(cells) // 2]


def place(app, cell) -> tuple[int, int]:
    return tuple(round(v) for v in app.camera.world_to_screen(cell[0] + 0.5, cell[1] + 0.5))


def snapshot(app) -> tuple:
    world, fire = app.state.world, app.state.fire.simulation
    return fire.tick, fire.state.tobytes(), fire.ticks_in_state.tobytes(), world.terrain.tobytes(), world.tree_count.tobytes()


# --- Inspect ----------------------------------------------------------------------------------

@pytest.mark.parametrize("terrain", [t for t in Terrain if t != Terrain.FIREBREAK])  # generated maps have no firebreaks
def test_inspecting_any_terrain_selects_and_changes_nothing(app, terrain):
    cell, before = cell_of(app, terrain), snapshot(app)
    click(app, place(app, cell))
    assert app.state.selected == cell and snapshot(app) == before


def test_no_click_in_inspect_mode_ever_ignites(app):
    """300 clicks all over the map area, paused and running."""
    view, rng = app.interface.layout.viewport, np.random.default_rng(1)
    for running in (False, True):
        if running:
            press(app, pygame.K_SPACE)
        for _ in range(150):
            click(app, (int(rng.integers(view.left, view.right)), int(rng.integers(view.top, view.bottom))))
        assert not app.state.fire.paused == running
        assert not app.state.fire.simulation.is_active and app.state.fire.simulation.tick == 0


def test_cells_can_be_inspected_while_the_fire_burns(app):
    fire = app.state.fire.simulation
    burning, other = cell_of(app, *FOREST_TYPES), cell_of(app, Terrain.WATER)
    assert app.state.ignite(*burning)
    press(app, pygame.K_SPACE)
    app.step(0.65)
    before = snapshot(app)
    for cell in (burning, other):
        click(app, place(app, cell))
        assert app.state.selected == cell and snapshot(app) == before
    assert not app.state.fire.paused and fire.tick == 3


# --- Ignite -----------------------------------------------------------------------------------

def test_ignite_starts_several_fires_without_selecting(app):
    press(app, pygame.K_f)
    cells = cells_of(app, *FOREST_TYPES)[::150]
    for number, cell in enumerate(cells, 1):
        click(app, place(app, cell))
        assert app.state.fire.simulation.state_at(*cell) == FireState.IGNITING
        assert app.state.fire.simulation.statistics().active == number
        assert app.status == f"Fire started at {cell[0]}, {cell[1]}"
    assert len(cells) > 5 and app.state.selected is None
    assert app.state.fire.paused and app.state.fire.simulation.tick == 0


@pytest.mark.parametrize("terrain", [t for t in Terrain if t not in (*FOREST_TYPES, Terrain.FIREBREAK)])
def test_other_terrain_is_refused_with_a_message(app, terrain):
    """Grass and bushes burn, but as before a fire can only be started in the forest."""
    press(app, pygame.K_f)
    before = snapshot(app)
    click(app, place(app, cell_of(app, terrain)))
    assert snapshot(app) == before and app.state.selected is None
    assert app.status == f"{TERRAIN_INFO[terrain].label}: only forest can be ignited"
    app.step(3.1)
    assert app.status == IGNITE.hint  # the message is brief


def test_burning_and_burned_cells_are_refused(app):
    cell = cell_of(app, *FOREST_TYPES)
    press(app, pygame.K_f)
    click(app, place(app, cell))
    for ticks, message in ((0, "already on fire"), (5, "already on fire"), (15, "already burned")):
        for _ in range(ticks):
            press(app, pygame.K_n)
        before = snapshot(app)
        click(app, place(app, cell))
        assert snapshot(app) == before and message in app.status


def test_the_tool_predicts_exactly_what_the_engine_accepts(app):
    """Cursor, outline and message rely on `problem`; it must agree with real ignition in every cell."""
    state, fire = app.state, app.state.fire.simulation
    for cell in cells_of(app, *FOREST_TYPES)[::200]:
        state.ignite(*cell)
    for _ in range(20):
        app.step_simulation()
    fire.clear(*next(cell for cell in cells_of(app, *FOREST_TYPES) if state.can_ignite(*cell)))
    original, accepted = fire.state.copy(), 0
    for row in range(state.world.rows):
        for col in range(state.world.cols):
            expected = IGNITE.problem(state, (col, row)) is None
            assert expected == (state.world.terrain[row, col] in FOREST_TYPES and original[row, col] == FireState.UNBURNED)
            assert state.ignite(col, row) == expected
            accepted += expected
    assert 0 < accepted < original.size


def test_clicks_beside_the_map_do_nothing_when_igniting(app):
    app.state.select((3, 3))
    press(app, pygame.K_f)
    view, before = app.interface.layout.viewport, snapshot(app)
    click(app, (view.left + 3, view.top + 3))
    assert snapshot(app) == before and app.state.selected == (3, 3)


@pytest.mark.parametrize("button", [1, 2, 3])
def test_dragging_in_ignite_mode_only_pans(app, button):
    press(app, pygame.K_f)
    col, row = min(cells_of(app, *FOREST_TYPES), key=lambda cell: abs(cell[0] - 30) + abs(cell[1] - 20))
    app.camera.scale = app.camera._target_scale = 60
    app.camera._target_centre, app.camera.x, app.camera.y = None, col + 0.5, row + 0.5
    x, y = app.interface.layout.viewport.center
    post(app, pygame.MOUSEBUTTONDOWN, pos=(x, y), button=button)
    seen = []
    for position, movement in ((40, 40), (80, 40), (40, -40), (0, -40)):  # back to the start, but still a drag
        post(app, pygame.MOUSEMOTION, pos=(x + position, y), rel=(movement, 0), buttons=(1, 0, 0))
        seen.append(app.camera.x)
    assert app.cursor == "drag" and len(set(seen)) > 1
    assert app.state.can_ignite(*app.camera.screen_to_cell(x, y))  # a click here would start a fire
    post(app, pygame.MOUSEBUTTONUP, pos=(x, y), button=button)
    assert not app.state.fire.simulation.is_active and app.cursor != "drag"


# --- Switching ----------------------------------------------------------------------------------

def test_buttons_and_keys_select_the_tools(app):
    for button, tool in zip(app.interface.tools, TOOLS):
        for other in TOOLS:
            app.select_tool(other)
            click(app, button.rect.center)
            assert app.state.tool is tool and [b.is_active() for b in app.interface.tools] == [t is tool for t in TOOLS]
            app.select_tool(other)
            press(app, ord(tool.shortcut.lower()))
            assert app.state.tool is tool
    assert not app.state.fire.simulation.is_active and app.state.selected is None


def test_the_active_button_is_highlighted(app):
    colors = []
    for tool in TOOLS:
        app.select_tool(tool)
        move(app, (-1, -1))
        app.step(1)
        colors.append([tuple(app.screen.get_at((b.rect.centerx, b.rect.top)))[:3] == PRIMARY for b in app.interface.tools])
    assert colors == [[tool is active for tool in TOOLS] for active in TOOLS]


@pytest.mark.parametrize("running", [False, True])
def test_switching_does_not_disturb_the_simulation(app, running):
    first, second = cells_of(app, *FOREST_TYPES)[0], cells_of(app, *FOREST_TYPES)[-1]
    fire = app.state.fire
    press(app, pygame.K_f)
    click(app, place(app, first))
    if running:
        press(app, pygame.K_SPACE)
        app.step(0.41)
    before = snapshot(app)
    for key in (pygame.K_i, pygame.K_f, pygame.K_i, pygame.K_f, pygame.K_ESCAPE):
        press(app, key)
        assert snapshot(app) == before and fire.paused is not running
    click(app, place(app, second))  # inspecting
    assert snapshot(app) == before and app.state.selected == second
    press(app, pygame.K_f)
    click(app, place(app, second))  # igniting at any time
    assert fire.simulation.state_at(*second) == FireState.IGNITING and fire.paused is not running
    tick = fire.simulation.tick
    if running:
        press(app, pygame.K_SPACE)
    press(app, pygame.K_n)
    assert fire.simulation.tick == tick + 1  # exactly one tick


def test_changing_the_tool_cancels_a_click_that_has_begun(app):
    position = place(app, cell_of(app, *FOREST_TYPES))
    post(app, pygame.MOUSEBUTTONDOWN, pos=position, button=1)
    press(app, pygame.K_f)
    post(app, pygame.MOUSEBUTTONUP, pos=position, button=1)
    assert not app.state.fire.simulation.is_active and app.state.selected is None


def test_escape_first_returns_to_inspect_and_then_leaves_fullscreen(app):
    app.state.select((4, 4))
    press(app, pygame.K_f)
    press(app, pygame.K_ESCAPE)
    assert app.state.tool is INSPECT and app.state.selected is None

    app.toggle_fullscreen()
    app.state.select((4, 4))
    press(app, pygame.K_f)
    press(app, pygame.K_ESCAPE)
    assert app.state.tool is INSPECT and app.state.selected is None and app.is_fullscreen
    press(app, pygame.K_ESCAPE)
    assert not app.is_fullscreen


def ignite_over_forest(app) -> tuple[int, int]:
    """Ignite is active, a fire burns and the mouse waits over a cell that could be ignited."""
    first, cell = cells_of(app, *FOREST_TYPES)[0], cells_of(app, *FOREST_TYPES)[-1]
    press(app, pygame.K_f)
    click(app, place(app, first))
    press(app, pygame.K_n)
    move(app, place(app, cell))
    assert app.state.tool is IGNITE and app.cursor == "crosshair" and app.state.can_ignite(*cell)
    return cell


def assert_everything_shows_inspect(app, cell, monkeypatch):
    """Button, pointer, outline and status, and finally a real click."""
    assert app.state.tool is INSPECT
    assert [button.is_active() for button in app.interface.tools] == [tool is INSPECT for tool in TOOLS]
    move(app, place(app, cell))
    assert app.cursor == "arrow"
    drawn = []
    with monkeypatch.context() as patch:
        patch.setattr(app.renderer, "_draw_cell_frame", lambda screen, camera, cell, color, alpha: drawn.append(color))
        app.render()
    assert drawn and FIRE not in drawn
    app.step(3.1)  # after the short confirmation
    assert app.status in ("Ready", "Cell selected")
    before = snapshot(app)
    click(app, place(app, cell))
    assert app.state.selected == cell and snapshot(app) == before


@pytest.mark.parametrize("action", ["reset fire button", "R", "reset button", "escape", "escape in the dialog"])
def test_resetting_and_escape_return_to_inspect(app, monkeypatch, action):
    cell = ignite_over_forest(app)
    if action == "R":
        press(app, pygame.K_r)
        assert app.cursor == "arrow"  # at once, without moving the mouse
    elif action == "escape":
        press(app, pygame.K_ESCAPE)
        assert app.cursor == "arrow"
    elif action == "escape in the dialog":
        press(app, pygame.K_m)
        press(app, pygame.K_ESCAPE)
        assert not app.dialog.is_open
    else:
        click(app, (app.interface.reset_fire if action == "reset fire button" else app.interface.reset).rect.center)
    if action in ("reset fire button", "R", "reset button"):
        assert app.state.fire.simulation.tick == 0 and not app.state.fire.simulation.is_active
        assert "reset" in app.status  # the confirmation is still shown
    assert_everything_shows_inspect(app, cell, monkeypatch)


def test_resetting_while_the_mouse_is_pressed_cannot_ignite(app):
    cell = ignite_over_forest(app)
    post(app, pygame.MOUSEBUTTONDOWN, pos=place(app, cell), button=1)
    press(app, pygame.K_r)
    post(app, pygame.MOUSEBUTTONUP, pos=place(app, cell), button=1)
    assert not app.state.fire.simulation.is_active


def test_new_maps_return_to_inspect_at_once(app, monkeypatch):
    for generate in (lambda: press(app, pygame.K_d), lambda: app.generate_map(8, MapConfig())):
        ignite_over_forest(app)
        generate()
        app.step(0)
        assert app.state.tool is INSPECT and app.cursor == "arrow"
        if app.progress is not None:  # nothing reacts while the map is being built
            press(app, pygame.K_f)
            assert app.state.tool is INSPECT
            assert not any(button.enabled for button in app.interface.tools)
        finish(app)
        for _ in range(200):
            app.camera.update(1 / 60)
        assert_everything_shows_inspect(app, cells_of(app, *FOREST_TYPES)[-1], monkeypatch)


def test_new_state_starts_with_inspect(one_world):
    assert AppState(one_world).tool is INSPECT


# --- Feedback and camera ----------------------------------------------------------------------------

def test_mouse_pointer_shows_what_a_click_would_do(app, monkeypatch):
    shown = []
    monkeypatch.setattr(pygame.mouse, "set_cursor", shown.append)
    forest, water = place(app, cell_of(app, *FOREST_TYPES)), place(app, cell_of(app, Terrain.WATER))
    expected = {INSPECT: ("arrow", "arrow"), IGNITE: ("crosshair", "invalid"),
                FIREBREAK: ("crosshair", "invalid"), RESTORE: ("invalid", "invalid")}
    for tool in TOOLS:
        app.select_tool(tool)
        for position, cursor in zip((forest, water), expected[tool]):
            move(app, position)
            assert app.cursor == cursor
    assert shown == [CURSORS["crosshair"], CURSORS["invalid"]] * 2
    move(app, app.interface.play.rect.center)
    assert app.cursor == "arrow"  # over the interface always the normal pointer
    move(app, forest)
    press(app, pygame.K_m)
    app.step(0)
    assert app.dialog.is_open and app.cursor == "arrow"
    app.dialog.close()


def test_orange_outline_only_on_cells_that_can_be_ignited(app, monkeypatch):
    drawn = []
    monkeypatch.setattr(app.renderer, "_draw_cell_frame", lambda screen, camera, cell, color, alpha: drawn.append((cell, color)))
    forest, water = cell_of(app, *FOREST_TYPES), cell_of(app, Terrain.WATER)

    def outlines(tool, cell, selected=None):
        app.select_tool(tool)
        app.state.select(selected)
        move(app, place(app, cell))
        drawn.clear()
        app.render()
        return list(drawn)

    assert outlines(IGNITE, forest) == [(forest, FIRE)]
    assert outlines(IGNITE, forest, selected=forest) == [(forest, FIRE)]
    assert outlines(IGNITE, forest, selected=water) == [(forest, FIRE), (water, PRIMARY)]
    assert outlines(IGNITE, water) == []
    assert outlines(INSPECT, water)[0][0] == water
    assert FIRE not in [color for _, color in outlines(INSPECT, forest)]


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.label)
def test_camera_works_with_every_tool(app, tool):
    app.select_tool(tool)
    camera, view = app.camera, app.interface.layout.viewport
    move(app, view.center)
    start = camera.scale
    post(app, pygame.MOUSEWHEEL, x=0, y=3, precise_x=0.0, precise_y=3.0)
    for _ in range(100):
        app.camera.update(1 / 60)
    assert camera.scale > start
    press(app, pygame.K_HOME)
    for _ in range(200):
        app.camera.update(1 / 60)
    assert camera.scale == pytest.approx(camera.min_scale) and app.state.tool is tool
    press(app, pygame.K_c)
    for _ in range(200):
        app.camera.update(1 / 60)
    assert camera.zoom_percent == pytest.approx(100)
    assert not app.state.fire.simulation.is_active and app.state.selected is None


def test_the_interface_never_uses_the_tool_on_the_map(app):
    """Clicks on all panels and bars while Ignite is active; buttons are left out because they do something else."""
    press(app, pygame.K_f)
    app.camera.scale = app.camera._target_scale = 60  # the map continues behind all panels
    app.camera._target_centre = None
    app.step(0)
    area, widgets = app.interface.layout, [widget.rect for widget in app.interface.widgets]
    count = 0
    for panel in (area.top, area.left, area.right, area.simulation, area.status):
        for x in range(panel.left + 2, panel.right, 61):
            for y in range(panel.top + 2, panel.bottom, 27):
                if pygame.Rect(x, y, 1, 1).collidelist(widgets) < 0:
                    click(app, (x, y))
                    count += 1
    assert count > 200 and not app.state.fire.simulation.is_active and app.state.selected is None


@pytest.mark.parametrize("size", [MIN_WINDOW, (1366, 768), (1600, 850), (1600, 900), (1920, 1080), (2560, 1440)])
def test_tools_card_fits_and_labels_are_complete(app, size):
    ui = app.interface
    ui.resize(*size)
    assert ui.layout.left.contains(ui.tools_card)
    above = ui.shortcut_card if ui.show_shortcuts else ui.legend_card
    assert ui.tools_card.top == above.bottom + 10
    for button in ui.tools:
        assert ui.tools_card.contains(button.rect)
        assert button.content_width <= button.rect.width - 4
    app._apply_size()


def test_shortcuts_are_unique_and_tools_do_not_need_pygame():
    reserved = set("nrmdgce")  # letters used by the application itself
    letters = [tool.shortcut.lower() for tool in TOOLS]
    assert len(set(letters)) == len(letters) and not reserved & set(letters)
    code = "import sys, firemind.tools, firemind.state; sys.exit('pygame' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
