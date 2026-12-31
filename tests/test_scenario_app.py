"""The complete application: editor tools, firebreaks, weather controls, results, saving, loading and unsaved work."""

import numpy as np
import pygame
import pytest
from test_painting import (button, cells_of, click, data, load, move, pictures, place, post, running_app, stroke, zoom)  # noqa: F401

from firemind import app as app_module
from firemind.config import MIN_WINDOW
from firemind.editor import EDITOR_TOOLS, HOUSE_TOOL
from firemind.simulation.fire_state import FireState
from firemind.simulation.runner import SimulationStatus
from firemind.simulation.weather import NORMAL, WEATHER_PRESETS, WindDirection
from firemind.tools import FIREBREAK, INSPECT, RESTORE
from firemind.world.terrain import FOREST_TYPES, VEGETATION, Terrain

GRASS, WATER = EDITOR_TOOLS[3:5]


@pytest.fixture
def app(running_app, tmp_path):  # noqa: F811
    """Every test begins with the generated map, normal weather and an empty folder for scenarios."""
    for dialog in running_app._dialogs:
        dialog.close()
    running_app.running = True
    running_app.cancel_editing()
    running_app.reset_map()
    load(running_app)
    running_app.set_speed(1)
    running_app.set_weather(NORMAL)
    running_app.interface.information.show("Map")
    running_app.scenario_folder = tmp_path / "scenarios"
    running_app.camera.fit(animate=False)
    move(running_app, (-1, -1))
    return running_app


def press(app, key, ctrl=False, text=""):
    post(app, pygame.KEYDOWN, key=key, unicode=text, mod=pygame.KMOD_LCTRL if ctrl else 0, scancode=0)


def draw(app, tool, *cells):
    """Hold the left button and move through these cells with a map tool."""
    app.select_tool(tool)
    button(app, pygame.MOUSEBUTTONDOWN, place(app, cells[0]))
    for cell in cells[1:]:
        move(app, place(app, cell), held=1)
    button(app, pygame.MOUSEBUTTONUP, place(app, cells[-1]))


def wait(app, frames=60):
    for _ in range(frames):
        app.step(1 / 60)


def assert_alike(first, second):
    """Painting the same cells in other portions rounds single pixels differently, but nobody can see it."""
    largest = max(first)
    difference = np.abs(np.frombuffer(first[largest], np.uint8).astype(int) - np.frombuffer(second[largest], np.uint8))
    assert difference.max() <= 4 and difference.mean() < 0.1


def burn_out(app):
    app.set_speed(8)
    app.toggle_simulation()
    while not app.state.fire.paused:
        app.step(0.1)


# --- Undo, redo and houses ------------------------------------------------------------------------------

def test_undo_and_redo_by_key_and_button(app):
    app.edit_map()
    before, panel = pictures(app), app.interface.editor_panel
    assert not panel.undo.enabled and not panel.redo.enabled
    app.set_brush_size(3)
    stroke(app, GRASS, (6, 32), (30, 31))  # one drag
    painted = dict(app.editor.changes)
    wait(app)
    after = pictures(app)
    assert painted and panel.undo.enabled
    press(app, pygame.K_z, ctrl=True)
    wait(app)
    assert not app.editor.has_changes and pictures(app) == before and panel.redo.enabled
    press(app, pygame.K_z, ctrl=True)
    assert app.status == "Nothing to undo"
    click(app, panel.redo.rect.center)
    wait(app)
    assert app.editor.changes == painted
    assert_alike(pictures(app), after)
    click(app, panel.undo.rect.center)
    press(app, pygame.K_y, ctrl=True)
    assert app.editor.changes == painted
    press(app, pygame.K_y, ctrl=True)
    assert app.status == "Nothing to redo"
    for key in (pygame.K_r, pygame.K_e, pygame.K_d, pygame.K_SPACE):  # other keys with Ctrl do nothing
        press(app, key, ctrl=True)
    assert app.editor.changes == painted


def test_house_tool_previews_builds_and_removes(app, monkeypatch):
    app.edit_map()
    click(app, app.interface.editor_panel.cards[6].rect.center)
    assert app.editor.tool is HOUSE_TOOL and app.interface.editor_panel.uses_houses
    planned = []
    original = app_module.draw_planned_house
    monkeypatch.setattr(app_module, "draw_planned_house", lambda s, c, house: (planned.append(house), original(s, c, house)))
    cell = next(c for c in cells_of(app.state.world, Terrain.GRASS) if not app.editor.house_problem(app.editor.planned_house(c)))
    move(app, place(app, cell))
    house = app.editor.planned_house(cell)
    assert planned[-1] == house and app.cursor == "crosshair" and set(app.brush_cells) == set(house.cells())
    button(app, pygame.MOUSEBUTTONDOWN, place(app, cell))
    move(app, place(app, (cell[0] + 5, cell[1])), held=1)  # moving on does not build a second one
    button(app, pygame.MOUSEBUTTONUP, place(app, (cell[0] + 5, cell[1])))
    assert app.editor.houses == (*app.state.world.houses, house) and app.status == "House built"
    water = cells_of(app.state.world, Terrain.WATER)[30]
    move(app, place(app, water))
    assert app.cursor == "invalid"
    click(app, place(app, water))
    assert len(app.editor.houses) == len(app.state.world.houses) + 1 and "Water" in app.status
    app.apply_edits()
    wait(app)
    assert house in app.state.world.houses and app.state.statistics.buildings == len(app.state.world.houses)
    assert app.state.unsaved and len(app.state.fire.simulation.damage.count()) == 3
    app.edit_map()
    app.select_editor_tool(HOUSE_TOOL)
    click(app, place(app, cell))
    assert house not in app.editor.houses and app.status == "House removed"
    for size, step in (((3, 2), 0), ((2, 3), 1), ((3, 3), 1), ((3, 3), 1)):
        app.change_brush_size(step) if step else None
        assert app.editor.house_size == size
    app.cancel_editing()
    assert house in app.state.world.houses


def test_houses_and_their_footpaths_survive_loading_and_disappear_with_reset(app):
    """Footpaths reach far beyond the cells of a house, so they have to be painted again, too."""
    generated = pictures(app)
    app.edit_map()
    app.select_editor_tool(HOUSE_TOOL)
    for cell in cells_of(app.state.world, Terrain.GRASS)[::9]:
        if not app.editor.house_at(cell):
            app._show_edits(app.editor.click_house(cell)[0])
    assert len(app.editor.houses) > len(app.state.world.houses) + 10
    app.apply_edits()
    wait(app)
    edited = pictures(app)
    save_as(app, "houses")
    app.reset_map()
    load(app)
    wait(app)
    assert_alike(pictures(app), generated)
    app.load_scenario(app.scenario_folder / "houses.json")
    load(app)
    wait(app)
    assert_alike(pictures(app), edited)


def test_new_houses_can_burn_down_at_once(app):
    """The fire starts right after applying, before the pictures of the new ruins have been prepared."""
    app.edit_map()
    app.select_editor_tool(HOUSE_TOOL)
    for cell in cells_of(app.state.world, Terrain.GRASS)[::9]:
        app.editor.click_house(cell) if not app.editor.house_at(cell) else None
    app._show_edits(app.editor.changes)
    new = set(app.editor.houses) - set(app.state.world.houses)
    app.apply_edits()
    assert len(new) > 10
    simulation = app.state.fire.simulation
    simulation.damage.heat[:] = 10**6  # all houses are destroyed, but no block is painted yet
    for cell in cells_of(app.state.world, *FOREST_TYPES)[::80]:
        app.state.ignite(*cell)
    app.set_speed(8)
    app.toggle_simulation()
    landscape = app.renderer.landscape
    wait(app, 100)
    assert landscape._outdated.any()
    app.state.fire.toggle() if not app.state.fire.paused else None
    for _ in range(3000):
        app.step(0)
        if not landscape._waiting and not landscape._outdated.any():
            break
    assert new <= set(landscape._ruin_grounds) and not landscape._outdated_ruins


def test_cancelling_water_and_houses_restores_every_pixel(app):
    before = pictures(app)
    app.edit_map()
    app.set_brush_size(5)
    stroke(app, WATER, (6, 32), (20, 33))
    app.select_editor_tool(HOUSE_TOOL)
    house = app.state.world.houses[0]
    click(app, place(app, (house.col, house.row)))
    wait(app)
    assert app.editor.has_changes and pictures(app) != before
    press(app, pygame.K_ESCAPE)
    wait(app)
    assert pictures(app) == before and not app.state.unsaved


# --- Firebreaks -------------------------------------------------------------------------------------------

def test_firebreaks_are_drawn_without_gaps_and_restored(app):
    before, world = pictures(app), app.state.world
    draw(app, FIREBREAK, (4, 33), (20, 30), (22, 36))
    built = set(app.state.world.cleared)
    assert len(built) > 15 and built == set(cells_of(app.state.world, Terrain.FIREBREAK)) and app.state.unsaved
    assert app.status == f"Firebreak: {len(built)} cells cleared" and app.state.live.firebreak_cells == len(built)
    assert app.state.selected is None and not app._dragging
    wait(app)
    assert pictures(app) != before
    draw(app, RESTORE, (4, 33), (20, 30), (22, 36))
    assert not app.state.world.cleared and app.status == f"Vegetation restored in {len(built)} cells"
    assert np.array_equal(app.state.world.terrain, world.terrain)
    wait(app)
    assert_alike(pictures(app), before)


def test_firebreaks_can_be_built_during_a_fire(app):
    cells = cells_of(app.state.world, *FOREST_TYPES)
    assert app.state.ignite(*cells[0])
    app.toggle_simulation()
    wait(app, 90)
    tick, burning = app.state.fire.simulation.tick, app.state.fire.simulation.state_at(*cells[0])
    assert tick and burning != FireState.UNBURNED
    draw(app, FIREBREAK, cells[-1])
    assert app.state.world.cleared.keys() == {cells[-1]} and not app.state.fire.paused
    draw(app, FIREBREAK, cells[0])
    assert "fire" in app.status and cells[0] not in app.state.world.cleared
    draw(app, RESTORE, cells[-1])
    assert "before the fire" in app.status and cells[-1] in app.state.world.cleared
    world = app.state.world
    press(app, pygame.K_r)
    assert app.state.world is world and app.state.fire.simulation.state_at(*cells[-1]) == FireState.CLEARED


def test_map_can_be_moved_with_the_right_button_while_drawing_tools_are_active(app):
    zoom(app, 40, (30, 20))
    app.select_tool(FIREBREAK)
    x, view = app.camera.x, app.interface.layout.viewport
    button(app, pygame.MOUSEBUTTONDOWN, view.center, 3)
    post(app, pygame.MOUSEMOTION, pos=(view.centerx + 60, view.centery), rel=(60, 0), buttons=(0, 0, 1))
    button(app, pygame.MOUSEBUTTONUP, (view.centerx + 60, view.centery), 3)
    assert app.camera.x < x and not app.state.world.cleared
    app.camera.fit(animate=False)


def test_edits_and_firebreaks_work_together(app):
    draw(app, FIREBREAK, (4, 33), (12, 33))
    built = set(app.state.world.cleared)
    app.edit_map()
    stroke(app, WATER, (4, 33), (7, 33))
    app.apply_edits()
    wait(app)
    left = set(app.state.world.cleared)
    assert left < built and left == set(cells_of(app.state.world, Terrain.FIREBREAK))
    draw(app, RESTORE, (4, 33), (12, 33))
    assert not app.state.world.cleared


# --- Weather ------------------------------------------------------------------------------------------------

def test_weather_controls_change_the_simulation(app):
    card = app.interface.information
    click(app, card.tabs._segment(2).center)
    assert card.page == "Weather"
    places = card.compass._places()
    for direction in (WindDirection.N, WindDirection.SW, WindDirection.CALM, WindDirection.E):
        click(app, tuple(round(v) for v in places[direction]))
        weather = app.state.weather
        assert weather.wind is direction and weather.is_calm == (direction is WindDirection.CALM)
        assert app.state.fire.simulation.weather is weather
    for name, slider in (("wind_speed", card.wind), ("temperature", card.temperature), ("humidity", card.humidity)):
        values = []
        for x in (slider.rect.left + 1, slider.rect.centerx, slider.rect.right - 2):
            click(app, (x, slider.rect.centery))
            values.append(getattr(app.state.weather, name))
        assert values[0] < values[1] < values[2], name
        assert app.state.fire.simulation.weather is app.state.weather
    assert (app.state.weather.wind_speed, app.state.weather.temperature, app.state.weather.humidity) == (60, 50, 100)


def test_presets_are_chosen_from_the_list(app):
    card, window = app.interface.information, app.screen.get_rect()
    card.show("Weather")
    app.step(0)
    for i, (name, weather) in enumerate(WEATHER_PRESETS.items()):
        click(app, card.preset.rect.center)
        assert card.preset.is_open
        area = card.preset.list_rect(window)
        assert window.contains(area)
        click(app, (area.centerx, round(area.top + area.height * (i + 0.5) / len(WEATHER_PRESETS))))
        assert app.state.weather == weather and not card.preset.is_open, name
    world = app.state.world
    click(app, card.preset.rect.center)
    click(app, app.interface.layout.viewport.center)  # beside the list: only closes it
    assert not card.preset.is_open and app.state.selected is None and app.state.world is world


def test_weather_stays_for_the_next_map_and_after_reset(app):
    app.set_weather(WEATHER_PRESETS["Extreme"])
    app.reset_fire()
    app.random_map()
    load(app)
    assert app.state.weather == app.state.fire.simulation.weather == WEATHER_PRESETS["Extreme"]
    app.generate_map(8, app_module.MapConfig())
    load(app)


# --- Results ------------------------------------------------------------------------------------------------

def test_results_appear_when_the_fire_is_out(app):
    draw(app, FIREBREAK, (4, 33), (12, 33))
    app.set_weather(WEATHER_PRESETS["Windy"])
    cell, world = cells_of(app.state.world, *FOREST_TYPES)[300], app.state.world
    results = []
    for _ in range(2):
        assert app.state.ignite(*cell) and not app.results.is_open
        burn_out(app)
        assert app.results.is_open and app.state.fire.status is SimulationStatus.EXTINGUISHED
        results.append(app.state.live)
        tick = app.state.fire.simulation.tick
        wait(app, 30)
        press(app, pygame.K_SPACE)  # the simulation waits behind the results
        assert app.state.fire.simulation.tick == tick
        click(app, app.results.restart.rect.center)
        assert not app.results.is_open and app.state.fire.simulation.tick == 0
        assert app.state.world is world and app.state.weather == WEATHER_PRESETS["Windy"]
    assert results[0] == results[1] and results[0].burned_cells > 20

    app.state.ignite(*cell)
    burn_out(app)
    click(app, app.results.inspect.rect.center)
    assert not app.results.is_open and app.state.fire.simulation.tick == results[0].tick  # the aftermath stays
    burned = next(c for c in cells_of(app.state.world, *VEGETATION) if app.state.fire.simulation.state_at(*c) == FireState.BURNED)
    app.select_tool(INSPECT)
    click(app, place(app, burned))
    assert app.state.selected == burned
    app.interface.information.show("Fire")
    app.step(0)


def test_results_after_single_steps_and_new_map(app):
    app.state.ignite(*cells_of(app.state.world, *FOREST_TYPES)[0])
    for _ in range(3000):
        press(app, pygame.K_n)
        if app.results.is_open:
            break
    assert app.results.is_open and not app.state.fire.simulation.is_active
    click(app, app.results.new_map.rect.center)
    assert app.dialog.is_open and not app.results.is_open
    app.dialog.close()


# --- Saving and loading ---------------------------------------------------------------------------------------

def save_as(app, name):
    press(app, pygame.K_s, ctrl=True)
    assert app.save_dialog.is_open
    app.save_dialog.name.set_text("")
    for letter in name:
        pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text=letter))
    app.step(0)
    press(app, pygame.K_RETURN)


def test_save_change_and_load(app):
    app.edit_map()
    stroke(app, WATER, (6, 32), (20, 33))
    app.select_editor_tool(HOUSE_TOOL)
    click(app, place(app, (app.state.world.houses[0].col, app.state.world.houses[0].row)))
    app.apply_edits()
    draw(app, FIREBREAK, (30, 34), (45, 36))
    app.set_weather(WEATHER_PRESETS["Humid"])
    wait(app)
    saved, picture = app.state.world, pictures(app)
    save_as(app, "My: map")
    assert not app.save_dialog.is_open and not app.state.unsaved and app.state.world.name == "My: map"
    assert [path.name for path in app.scenario_folder.iterdir()] == ["My_ map.json"]

    app.reset_map()
    load(app)
    app.set_weather(NORMAL)
    assert not app.state.world.cleared
    press(app, pygame.K_o, ctrl=True)
    assert [entry.name for entry in app.load_dialog.list.entries] == ["My: map"]
    click(app, app.load_dialog.load.rect.center)
    assert app.progress and app.status == "Loading scenario"
    load(app)
    wait(app)
    assert data(app.state.world) == data(saved) and app.state.world.cleared == saved.cleared
    assert app.state.weather == app.state.fire.simulation.weather == WEATHER_PRESETS["Humid"] and not app.state.unsaved
    assert_alike(pictures(app), picture)

    loaded = app.state.world
    app.state.ignite(*cells_of(loaded, *FOREST_TYPES)[3])
    app.step_simulation()
    press(app, pygame.K_r)
    assert app.state.world is loaded  # Reset Fire keeps the scenario, Reset brings back the generated map
    click(app, app.interface.reset.rect.center)
    load(app)
    assert not app.state.world.cleared and np.count_nonzero(app.state.world.terrain != loaded.terrain) > 10


def test_damaged_files_and_failed_saving_change_nothing(app, monkeypatch):
    world, renderer = app.state.world, app.renderer
    save_as(app, "a")
    path = app.scenario_folder / "a.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"seed":8', '"seed":9'), encoding="utf-8")
    named = app.state.world
    app.load_scenario(path)
    load(app)
    assert "Not loaded" in app.status and app.state.world is named and app.renderer is renderer and app._fire_ready
    app.load_scenario(app.scenario_folder / "missing.json")
    load(app)
    assert "Not loaded" in app.status and data(app.state.world) == data(world)

    def fail(*_):
        raise app_module.ScenarioError("The disk is full")

    monkeypatch.setattr(app_module, "save_scenario", fail)
    draw(app, FIREBREAK, (4, 33), (12, 33))
    save_as(app, "b")
    assert app.save_dialog.is_open and app.save_dialog.error == "The disk is full" and app.state.unsaved
    press(app, pygame.K_ESCAPE)
    assert not app.save_dialog.is_open


@pytest.mark.parametrize("action", ["reset", "dice", "D", "load", "generate"])
def test_unsaved_work_is_never_lost_without_a_question(app, action):
    save_as(app, "other")
    draw(app, FIREBREAK, (4, 33), (12, 33))
    world, path = app.state.world, app.scenario_folder / "other.json"
    start = {"reset": lambda: click(app, app.interface.reset.rect.center), "dice": lambda: click(app, app.interface.random_map.rect.center),
             "D": lambda: press(app, pygame.K_d), "load": lambda: app.ask_to_load_scenario(path),
             "generate": lambda: app.ask_to_generate_map(5, app_module.MapConfig())}[action]
    start()
    assert app.confirm.is_open and app.progress is None and app.state.world is world
    click(app, app.confirm.cancel.rect.center)
    assert not app.confirm.is_open and app.state.world is world and app.progress is None
    save_as(app, "mine")
    start()
    assert not app.confirm.is_open and app.progress  # nothing to lose any more
    load(app)
    app.generate_map(8, app_module.MapConfig())
    load(app)


def test_closing_the_window_asks_once(app):
    post(app, pygame.QUIT)
    assert not app.running
    app.running = True
    app.edit_map()
    stroke(app, GRASS, (6, 32), (30, 31))
    post(app, pygame.QUIT)
    assert app.running and app.confirm.is_open and app.editor.has_changes
    press(app, pygame.K_ESCAPE)
    assert app.running and app.editor.has_changes
    post(app, pygame.QUIT)
    post(app, pygame.QUIT)
    assert not app.running
    app.running = True


# --- Layout ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [MIN_WINDOW, (1366, 768), (1600, 900), (1920, 1080), (2560, 1440)])
def test_every_page_and_dialog_fits(app, size):
    ui = app.interface
    ui.resize(*size)
    screen, window = pygame.Surface(size), pygame.Rect((0, 0), size)
    for page in ("Map", "Fire", "Weather"):
        ui.information.show(page)
        widgets = [widget.rect for widget in ui.widgets]
        for i, rect in enumerate(widgets):
            assert rect.collidelist(widgets[i + 1:]) == -1 and window.contains(rect)
        assert ui.layout.right.contains(ui.stats_card) and all(ui.stats_card.contains(w.rect) for w in ui.information.widgets)
        ui.information.draw(screen)
    assert ui.layout.left.contains(ui.legend_card) and ui.layout.left.contains(ui.tools_card)
    app.results.open(app.state.live, app.state.weather.summary)
    app.save_dialog.open("Name", app.scenario_folder)
    app.load_dialog.open([])
    for dialog in (app.results, app.save_dialog, app.load_dialog):
        dialog.resize(*size)
        assert window.contains(dialog.rect) and all(dialog.rect.contains(widget.rect) for widget in dialog.widgets)
        dialog.draw(screen)
        dialog.close()
    app._apply_size()
