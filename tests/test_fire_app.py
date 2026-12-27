"""The fire simulation inside the application: keys, clicks, timing and overlay."""

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.config import MIN_WINDOW
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.terrain import FOREST_TYPES, Terrain


@pytest.fixture(scope="module")
def running_app():
    application = App(seed=8)
    finish(application)
    yield application
    pygame.quit()


@pytest.fixture
def app(running_app):
    running_app.camera.fit(animate=False)
    running_app.state.select(None)
    running_app.reset_fire()
    return running_app


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def press(app, key):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0))
    app.step(0)  # no time passes, so only the key can change the simulation


def click(app, position):
    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        pygame.event.post(pygame.event.Event(kind, pos=position, button=1))
    app.step(0)


def cell_of(app, *terrains) -> tuple[int, int]:
    """A cell of one of the terrains, away from the border and the fire strip."""
    cells = np.argwhere(np.isin(app.state.world.terrain[3:30, 3:-3], terrains)) + 3
    row, col = cells[len(cells) // 2]
    return int(col), int(row)


def click_cell(app, cell):
    x, y = app.camera.world_to_screen(cell[0] + 0.5, cell[1] + 0.5)
    click(app, (round(x), round(y)))


def map_pixels(app) -> np.ndarray:
    app.mouse = (-1, -1)
    app.time = 0.0  # the water always shows the same phase
    app.step(0)
    return pygame.surfarray.array3d(app.screen.subsurface(app.interface.layout.viewport))


def test_click_ignites_forest_and_still_selects(app):
    cell = cell_of(app, *FOREST_TYPES)
    click_cell(app, cell)
    simulation = app.state.fire.simulation
    assert app.state.selected == cell
    assert simulation.state_at(*cell) == FireState.IGNITING
    assert simulation.statistics().active == 1 and simulation.tick == 0  # still paused


@pytest.mark.parametrize("terrain", [t for t in Terrain if t not in FOREST_TYPES])
def test_click_on_other_terrain_only_selects(app, terrain):
    cell = cell_of(app, terrain)
    click_cell(app, cell)
    assert app.state.selected == cell and not app.state.fire.simulation.is_active


def test_dragging_does_not_ignite(app):
    x, y = (round(v) for v in app.camera.world_to_screen(*(v + 0.5 for v in cell_of(app, *FOREST_TYPES))))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(x + 30, y), rel=(30, 0), buttons=(1, 0, 0)))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x + 30, y), button=1))
    app.step(0)
    assert not app.state.fire.simulation.is_active


def test_keys_control_the_simulation(app):
    world, fire = app.state.world, app.state.fire
    click_cell(app, cell_of(app, *FOREST_TYPES))
    assert fire.paused
    app.step(1.0)
    assert fire.simulation.tick == 0
    press(app, pygame.K_n)
    press(app, pygame.K_n)
    assert fire.simulation.tick == 2 and fire.paused and not app.dialog.is_open
    press(app, pygame.K_SPACE)
    assert not fire.paused
    press(app, pygame.K_n)
    assert fire.simulation.tick == 2  # no single steps while running
    app.step(1.0)
    assert fire.simulation.tick == 7
    press(app, pygame.K_SPACE)
    app.step(1.0)
    assert fire.simulation.tick == 7

    camera = (app.camera.x, app.camera.y, app.camera.scale)
    press(app, pygame.K_r)
    assert fire.simulation.tick == 0 and not fire.simulation.is_active and fire.paused
    assert app.state.world is world and app.state.selected and camera == (app.camera.x, app.camera.y, app.camera.scale)


def test_new_map_dialog_has_its_own_key_and_holds_the_fire(app):
    click_cell(app, cell_of(app, *FOREST_TYPES))
    press(app, pygame.K_SPACE)
    press(app, pygame.K_m)
    assert app.dialog.is_open
    for key in (pygame.K_n, pygame.K_r, pygame.K_SPACE):
        press(app, key)
    app.step(1.0)
    assert app.state.fire.simulation.tick == 0 and app.state.fire.simulation.is_active
    press(app, pygame.K_ESCAPE)
    app.step(1.0)
    assert app.state.fire.simulation.tick == 5


@pytest.mark.parametrize("fps", [15, 144])
def test_drawing_speed_does_not_change_the_fire(app, fps):
    def play(fps):
        app.reset_fire()
        app.state.ignite(*cell_of(app, *FOREST_TYPES))
        app.toggle_simulation()
        for _ in range(fps * 4):
            app.step(1 / fps)
        return app.state.fire.simulation.tick, app.state.fire.simulation.state.copy()

    (ticks, state), (other_ticks, other_state) = play(60), play(fps)
    assert ticks == other_ticks == 20 and np.array_equal(state, other_state)


def test_overlay_shows_the_fire_and_disappears_after_reset(app, monkeypatch):
    monkeypatch.setattr(app.interface, "fire_strip", pygame.Rect(-2000, -2000, 624, 30))  # compare only the map
    # Firelight and smoke of the neighbours would cover the ash; they have their own tests.
    monkeypatch.setattr(app.renderer.effects, "enabled", False)
    clean = map_pixels(app)
    cell = cell_of(app, *FOREST_TYPES)
    app.state.ignite(*cell)
    for _ in range(16):
        app.step_simulation()
    burning = map_pixels(app)
    view = app.interface.layout.viewport
    x, y = app.camera.world_to_screen(cell[0] + 0.5, cell[1] + 0.5)
    x, y = round(x) - view.left, round(y) - view.top
    assert burning[x, y].sum() < clean[x, y].sum()  # the first cell is burned: darker
    assert 0 < (burning != clean).any(axis=2).mean() < 0.5
    app.reset_fire()
    assert np.array_equal(map_pixels(app), clean)


def test_strip_stays_inside_the_map_area_and_catches_clicks(app):
    for size in (MIN_WINDOW, (1366, 768), (1920, 1080)):
        app.interface.resize(*size)
        assert app.interface.layout.viewport.contains(app.interface.fire_strip)
    app._apply_size()
    app.camera.scale = app.camera._target_scale = 60  # now the map lies behind the strip
    app.camera._target_centre = None
    before = app.state.selected
    click(app, app.interface.fire_strip.center)
    assert app.state.selected == before and not app.state.fire.simulation.is_active


def test_fire_can_be_drawn_at_every_zoom_and_place(app):
    app.state.ignite(*cell_of(app, *FOREST_TYPES))
    for _ in range(12):
        app.step_simulation()
    for scale in (app.camera.min_scale, 24, 60, 96):
        for x, y in ((0, 0), (30, 20), (60, 40)):
            app.camera.scale = app.camera._target_scale = scale
            app.camera._target_centre, app.camera.x, app.camera.y = None, x, y
            app.camera._clamp()
            app.step(0)


def test_reset_button_and_new_maps_start_without_fire(app):
    app.state.ignite(*cell_of(app, *FOREST_TYPES))
    app.toggle_simulation()
    click(app, app.interface.reset.rect.center)
    assert app.state.fire.paused and not app.state.fire.simulation.is_active
    assert app.state.fire.simulation.tick == 0

    app.state.ignite(*cell_of(app, *FOREST_TYPES))
    app.toggle_simulation()
    app.generate_map(3, MapConfig(size=MapSize.SMALL))
    finish(app)
    fire = app.state.fire
    assert fire.simulation.state.shape == (30, 40)
    assert fire.paused and not fire.simulation.is_active


@pytest.mark.parametrize("fps", [20, 60])
def test_application_and_headless_engine_produce_the_same_fire(app, fps):
    """The complete program with all graphics against the bare engine, which never draws anything."""
    world = app.state.world
    cells = np.argwhere(np.isin(world.terrain, FOREST_TYPES))[::170]
    headless = FireSimulation.for_world(world)
    for row, col in cells:
        assert app.state.ignite(int(col), int(row)) and headless.ignite(int(col), int(row))
    app.toggle_simulation()
    frame, compared = 0, 0
    while not app.state.fire.paused:
        if frame % 40 == 20:  # looking around must not matter either
            app.camera.zoom_by(1.3 if frame % 80 == 20 else 1 / 1.3, app.interface.layout.viewport.center)
        app.step(1 / fps)
        frame += 1
        simulation = app.state.fire.simulation
        if simulation.tick > headless.tick:
            headless.step()
            compared += 1
            assert simulation.tick == headless.tick
            assert np.array_equal(simulation.state, headless.state)
            assert np.array_equal(simulation.ticks_in_state, headless.ticks_in_state)
            assert np.array_equal(simulation.damage.heat, headless.damage.heat)
    assert not headless.is_active and compared == headless.tick > 50
    assert frame == pytest.approx(headless.tick * fps / 5, abs=2)  # five ticks per second
    assert headless.damage.heat.any()  # houses were hit as well
    assert simulation._random.bit_generator.state == headless._random.bit_generator.state


def test_fire_goes_out_pauses_at_that_tick_and_everything_can_go_on(app):
    """Extinction in the complete program: exact tick, then ignition, resume, second extinction and reset."""
    simulation = app.state.fire.simulation

    def burn_until_out():
        press(app, pygame.K_SPACE)
        assert not app.state.fire.paused
        while not app.state.fire.paused:
            before = simulation.tick
            active = simulation.is_active
            app.step(1 / 20)
            assert active and simulation.tick - before <= 1  # never one tick longer than there is fire
        statistics = simulation.statistics()
        for state in (FireState.IGNITING, FireState.BURNING, FireState.SMOLDERING):
            assert statistics.cells[state] == 0
        out_at, final = simulation.tick, simulation.state.copy()
        for _ in range(40):  # two seconds later
            app.step(1 / 20)
        assert app.state.fire.paused and simulation.tick == out_at
        assert np.array_equal(simulation.state, final)
        return out_at

    assert app.state.ignite(*cell_of(app, *FOREST_TYPES))
    first = burn_until_out()

    unburned = (simulation.state == FireState.UNBURNED) & np.isin(app.state.world.terrain, FOREST_TYPES)
    row, col = np.argwhere(unburned)[0]
    assert app.state.ignite(int(col), int(row)) and simulation.tick == first
    assert burn_until_out() >= first + 2 + 8 + 4  # counting goes on from where it stopped

    press(app, pygame.K_r)
    assert app.state.fire.paused and simulation.tick == 0
    assert not np.isin(simulation.state, (FireState.IGNITING, FireState.BURNING, FireState.SMOLDERING,
                                          FireState.BURNED)).any()
    assert app.state.ignite(*cell_of(app, *FOREST_TYPES))
    assert burn_until_out() == first  # the same fire again
