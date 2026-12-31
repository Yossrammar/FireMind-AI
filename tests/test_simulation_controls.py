"""Speed of the simulation and the control bar below the map."""

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.config import MIN_WINDOW, SIMULATION_SPEEDS
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireParameters, FireState
from firemind.simulation.runner import SimulationRunner, SimulationStatus
from firemind.ui import interface as interface_module
from firemind.ui.layout import ONE_ROW_WIDTH, SIMULATION_HEIGHTS, compute_layout
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.terrain import FOREST_TYPES, Terrain
from test_fire_validation import scenario

WINDOWS = (MIN_WINDOW, (1366, 768), (1579, 900), (1600, 900), (1920, 1080), (2560, 1440), (3440, 1440))


# --- Timing, without graphics ----------------------------------------------------------------------

class RecordedFire(FireSimulation):
    """Notes every single tick, so that a skipped or doubled one would be noticed."""

    def step(self) -> None:
        super().step()
        self.__dict__.setdefault("history", []).append((self.tick, self.state.tobytes(), self.damage.heat.tobytes()))


def new_runner(speed=1, **parameters) -> SimulationRunner:
    terrain = np.full((25, 25), Terrain.SPARSE_FOREST)
    terrain[:, 23] = Terrain.WATER  # the last column is safe and remains for a second fire
    fire = FireSimulation(terrain, seed=11, parameters=FireParameters(**parameters))
    fire.ignite(12, 12)
    runner = SimulationRunner(fire)
    runner.set_speed(speed)
    return runner


def endless_runner(speed=1) -> SimulationRunner:
    return new_runner(speed, spread_probability=0, burning_ticks=10**6)


@pytest.mark.parametrize("number", (3, 7, 14, 22, 35, 51))
def test_every_speed_gives_the_same_fire(number):
    """Same map, seed and ignitions (also during the fire): every tick, the final grid and the statistics."""
    world, actions = scenario(number)
    results, frames = [], []
    for speed in SIMULATION_SPEEDS:
        runner = SimulationRunner(RecordedFire.for_world(world))
        runner.set_speed(speed)
        fire, inputs, count = runner.simulation, dict(actions), 0
        while inputs or fire.is_active:
            for kind, col, row in inputs.pop(fire.tick, ()):
                (fire.ignite if kind == "igniting" else fire.clear)(col, row)
            if runner.paused:
                runner.toggle()
            before = fire.tick
            runner.advance(1 / 60)
            count += 1
            assert fire.tick - before <= 1  # 60 frames per second show every tick, even at 8x
        assert runner.paused and runner.status is SimulationStatus.EXTINGUISHED
        results.append((fire.history, fire.state.tobytes(), fire.statistics(), fire._random.bit_generator.state))
        frames.append(count)
    assert all(result == results[0] for result in results[1:])
    assert [tick for tick, *_ in results[0][0]] == list(range(1, results[0][2].tick + 1))
    for speed, count in zip(SIMULATION_SPEEDS, frames):  # only the duration differs
        assert count == pytest.approx(results[0][2].tick * 60 / (5 * speed), abs=2)


@pytest.mark.parametrize("fps", [10, 30, 60, 144])
@pytest.mark.parametrize("speed", SIMULATION_SPEEDS)
def test_speed_multiplies_the_five_ticks_per_second(speed, fps):
    runner = endless_runner(speed)
    runner.toggle()
    for _ in range(20 * fps):
        runner.advance(1 / fps)
    assert runner.simulation.tick == 100 * speed


def test_slow_frames_are_caught_up_tick_by_tick():
    fast, plain = new_runner(8), new_runner().simulation
    fast.toggle()
    fast.advance(0.1)  # the longest frame the application passes on
    for _ in range(4):
        plain.step()
    assert fast.simulation.tick == 4 and np.array_equal(fast.simulation.state, plain.state)


def test_a_new_speed_keeps_the_part_of_the_tick_that_has_passed():
    runner = endless_runner()
    runner.toggle()
    runner.advance(0.15)  # three quarters of a tick
    runner.set_speed(0.25)
    runner.advance(0.19)
    assert runner.simulation.tick == 0
    runner.advance(0.01)
    assert runner.simulation.tick == 1
    runner.advance(0.6)  # again three quarters, now at a quarter of the speed
    for speed in SIMULATION_SPEEDS * 5:
        runner.set_speed(speed)  # changing the speed alone never makes a tick
    runner.advance(0)
    assert runner.simulation.tick == 1
    runner.advance(0.006)
    assert runner.simulation.tick == 1
    runner.advance(0.001)
    assert runner.simulation.tick == 2


def test_changing_speed_pausing_and_stepping_at_random_does_not_change_the_fire():
    runner, plain, rng = new_runner(), new_runner().simulation, np.random.default_rng(4)
    used = set()
    while runner.simulation.is_active:
        action = rng.integers(6)
        if action == 0:
            runner.toggle()
        elif action == 1:
            runner.step_once()
        elif action == 2:
            runner.set_speed(SIMULATION_SPEEDS[rng.integers(len(SIMULATION_SPEEDS))])
            used.add(runner.speed)
        else:
            runner.advance(float(rng.uniform(0, 0.1)))
        while plain.tick < runner.simulation.tick:
            plain.step()
        assert np.array_equal(plain.state, runner.simulation.state)
        assert np.array_equal(plain.ticks_in_state, runner.simulation.ticks_in_state)
    assert used == set(SIMULATION_SPEEDS) and not plain.is_active


@pytest.mark.parametrize("speed", SIMULATION_SPEEDS)
def test_no_jump_after_a_break_and_exact_stop_at_every_speed(speed):
    runner = new_runner(speed)
    fire = runner.simulation
    runner.toggle()
    while fire.tick < 5:
        runner.advance(1 / 60)
    runner.toggle()
    runner.advance(3600)  # an hour passes while paused
    assert fire.tick == 5
    runner.toggle()
    runner.advance(0.1 / (5 * speed))  # a tenth of a tick
    assert fire.tick <= 6

    plain = new_runner().simulation
    while plain.is_active:
        plain.step()
    runner.advance(3600)
    assert runner.paused and fire.tick == plain.tick and np.array_equal(fire.state, plain.state)

    # A second fire starts at the chosen speed, without any of the time that was left over.
    assert fire.ignite(24, 0)
    runner.toggle()
    runner.advance(0.95 / (5 * speed))
    assert fire.tick == plain.tick
    runner.advance(0.05 / (5 * speed))
    assert fire.tick == plain.tick + 1


def test_reset_keeps_the_speed_and_unknown_speeds_are_rejected():
    runner = SimulationRunner(FireSimulation(np.full((3, 3), Terrain.GRASS)))
    assert runner.speed == 1
    runner.set_speed(4)
    runner.reset()
    assert runner.speed == 4 and runner.paused
    for wrong in (0, -1, 3, 16):
        with pytest.raises(ValueError):
            runner.set_speed(wrong)
    assert runner.speed == 4


def test_status_of_the_simulation():
    runner = SimulationRunner(FireSimulation(np.array([[Terrain.GRASS, Terrain.WATER, Terrain.GRASS]])))
    assert runner.status is SimulationStatus.READY
    runner.step_once()
    assert runner.status is SimulationStatus.PAUSED  # time has passed, but nothing has burned
    runner.reset()
    runner.simulation.ignite(0, 0)
    assert runner.status is SimulationStatus.READY
    runner.toggle()
    assert runner.status is SimulationStatus.RUNNING
    runner.advance(1)
    runner.toggle()
    assert runner.status is SimulationStatus.PAUSED
    runner.toggle()
    runner.advance(10)
    assert runner.status is SimulationStatus.EXTINGUISHED
    runner.simulation.ignite(2, 0)
    assert runner.status is SimulationStatus.PAUSED
    runner.reset()
    assert runner.status is SimulationStatus.READY


# --- Control bar in the application ------------------------------------------------------------------

@pytest.fixture(scope="module")
def running_app():
    application = App(seed=8)
    finish(application)
    yield application
    pygame.quit()


@pytest.fixture
def app(running_app):
    for dialog in running_app._dialogs:
        dialog.close()
    running_app.camera.fit(animate=False)
    running_app.state.select(None)
    running_app.reset_fire()
    running_app.set_speed(1)
    move(running_app, (-1, -1))
    return running_app


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def press(app, key):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0))
    app.step(0)


def click(app, position):
    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        pygame.event.post(pygame.event.Event(kind, pos=position, button=1))
    app.step(0)


def move(app, position):
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=position, rel=(0, 0), buttons=(0, 0, 0)))
    app.step(0)


def light_fire(app, number=1):
    for row, col in np.argwhere(np.isin(app.state.world.terrain, FOREST_TYPES))[::170][:number]:
        assert app.state.ignite(int(col), int(row))


def choose_speed(app, speed):
    click(app, app.interface.speed._segment(SIMULATION_SPEEDS.index(speed)).center)


def test_buttons_and_keys_stay_synchronized(app):
    ui, fire = app.interface, app.state.fire
    light_fire(app)
    for toggle in (lambda: click(app, ui.play.rect.center), lambda: press(app, pygame.K_SPACE)):
        app.step(0)
        assert (ui.play.icon_name, ui.step.enabled, fire.status) == ("play", True, SimulationStatus.READY)
        assert "Start" in ui.play.tooltip
        toggle()
        assert (ui.play.icon_name, ui.step.enabled, fire.status) == ("pause", False, SimulationStatus.RUNNING)
        toggle()
        assert (ui.play.icon_name, ui.step.enabled, fire.status) == ("play", True, SimulationStatus.READY)
    click(app, ui.step.rect.center)
    press(app, pygame.K_n)
    assert fire.simulation.tick == 2 and fire.status is SimulationStatus.PAUSED and "Resume" in ui.play.tooltip
    press(app, pygame.K_SPACE)
    click(app, ui.step.rect.center)
    assert fire.simulation.tick == 2 and not fire.paused  # disabled while running


def test_button_shows_play_again_when_the_fire_goes_out(app):
    ui, fire = app.interface, app.state.fire
    light_fire(app)
    choose_speed(app, 8)
    click(app, ui.play.rect.center)
    while not fire.paused:
        app.step(0.1)
    assert ui.play.icon_name == "play" and ui.step.enabled and fire.status is SimulationStatus.EXTINGUISHED


def test_reset_button_keeps_map_camera_selection_and_speed(app):
    ui, fire, world = app.interface, app.state.fire, app.state.world
    app.step(0)
    assert not ui.reset_fire.enabled  # nothing to reset
    light_fire(app)
    app.state.select((5, 5))
    app.camera.zoom_by(2)
    for _ in range(200):
        app.camera.update(1 / 60)
    choose_speed(app, 4)
    camera = app.camera.x, app.camera.y, app.camera.scale
    click(app, ui.play.rect.center)
    app.step(0.1)
    assert ui.reset_fire.enabled and fire.simulation.tick == 2
    click(app, ui.reset_fire.rect.center)
    assert fire.simulation.tick == 0 and fire.paused and not fire.simulation.is_active and fire.speed == 4
    assert app.state.world is world and app.state.selected == (5, 5) and app.state.fire is fire
    assert camera == (app.camera.x, app.camera.y, app.camera.scale)
    assert not ui.reset_fire.enabled and ui.play.icon_name == "play"


def test_speed_is_chosen_by_click_and_highlighted(app):
    ui, fire = app.interface, app.state.fire
    pictures = set()
    for speed in SIMULATION_SPEEDS:
        choose_speed(app, speed)
        assert fire.speed == ui.speed.read() == speed
        pictures.add(pygame.image.tobytes(app.screen.subsurface(ui.speed.rect), "RGB"))
        move(app, ui.speed._segment(SIMULATION_SPEEDS.index(speed)).center)
        assert ui.speed.tooltip == f"Simulation speed {speed:g}×: {5 * speed:g} ticks per second"
        move(app, (-1, -1))
    assert len(pictures) == len(SIMULATION_SPEEDS)
    click(app, ui.reset.rect.center)
    assert app.state.fire.speed == 8  # stays until the user changes it


def test_speed_changes_neither_animation_nor_camera(app):
    """The clock of flames and smoke follows real time; only the simulation gets faster."""
    clocks, ticks = [], []
    for speed in (1, 8):
        app.reset_fire()
        light_fire(app)
        app.set_speed(speed)
        app.toggle_simulation()
        before = app.renderer.effects.time, app.time
        for _ in range(12):
            app.step(1 / 60)
        clocks.append((app.renderer.effects.time - before[0], app.time - before[1]))
        ticks.append(app.state.fire.simulation.tick)
    assert clocks[0] == pytest.approx(clocks[1]) and clocks[0] == pytest.approx((0.2, 0.2))
    assert ticks == [1, 8]


def test_complete_application_gives_the_same_fire_at_every_speed(app):
    results = []
    for speed in SIMULATION_SPEEDS:
        app.reset_fire()
        light_fire(app, 20)
        choose_speed(app, speed)
        press(app, pygame.K_SPACE)
        while not app.state.fire.paused:
            app.step(0.1)
        app.results.close()
        fire = app.state.fire.simulation
        results.append((fire.statistics(), fire.state.tobytes(), fire.damage.heat.tobytes()))
    assert all(result == results[0] for result in results[1:])
    assert results[0][0].tick > 30 and results[0][0].cells[FireState.BURNED] > 500


def test_mouse_on_the_bar_never_reaches_the_map(app):
    app.camera.scale = app.camera._target_scale = 60  # the map continues behind the bar
    app.camera._target_centre = None
    app.step(0)
    bar = app.interface.layout.simulation
    camera = app.camera.x, app.camera.y, app.camera.scale
    for x in range(bar.left, bar.right, 23):
        for y in range(bar.top, bar.bottom, 9):
            click(app, (x, y))
            assert app.state.selected is None and not app.state.fire.simulation.is_active
            assert app.hovered_cell is None
    move(app, bar.center)
    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=3, precise_x=0.0, precise_y=3.0))
    app.step(0)
    assert camera == (app.camera.x, app.camera.y, app.camera.scale)


def test_pressing_on_the_map_and_releasing_on_the_bar_does_nothing(app):
    app.camera.scale = app.camera._target_scale = 60
    app.camera._target_centre = None
    app.step(0)
    bar, play = app.interface.layout.simulation, app.interface.play.rect
    for start, end in (((play.centerx, bar.top - 1), (play.centerx, bar.top + 2)), ((play.centerx, bar.top - 9), play.center)):
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=start, button=1))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=end, rel=(0, 0), buttons=(1, 0, 0)))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=end, button=1))
        app.step(0)
        assert app.state.selected is None and not app.state.fire.simulation.is_active and app.state.fire.paused


def test_bar_is_disabled_while_a_map_is_generated(app):
    app.set_speed(2)
    app.generate_map(3, MapConfig(size=MapSize.SMALL))
    app.step(0)
    assert app.progress is not None
    assert not any(widget.enabled for widget in app.interface.simulation_widgets)
    click(app, app.interface.play.rect.center)
    choose_speed(app, 8)
    assert app.state.fire.paused and app.state.fire.speed == 2
    finish(app)
    app.step(0)
    assert app.interface.play.enabled and app.state.fire.speed == 2 and app.state.fire.status is SimulationStatus.READY
    app.generate_map(8, MapConfig())
    finish(app)


@pytest.mark.parametrize("size", WINDOWS)
def test_nothing_in_the_bar_is_cut_off_or_overlaps(app, size, monkeypatch):
    """With the largest numbers that are possible and the longest status."""
    ui, fire = app.interface, app.state.fire
    drawn = []

    def recording(surface, text, position, *args, **kwargs):
        rect = original(surface, text, position, *args, **kwargs)
        drawn.append((text, rect))
        return rect

    original = interface_module.draw_text
    monkeypatch.setattr(interface_module, "draw_text", recording)
    screen = pygame.Surface(size)
    ui.resize(*size)
    bar = ui.layout.simulation
    assert (bar.height == SIMULATION_HEIGHTS[0]) == (bar.width >= ONE_ROW_WIDTH)
    for started in (False, True):
        fire.simulation.tick = 9999 if started else 0
        if started:
            fire.simulation.state[:] = FireState.BURNED
            stats = fire.simulation.statistics()
            stats.cells.update(dict.fromkeys(FireState, 5400))
            stats.houses.update(dict.fromkeys(stats.houses, 15))
            monkeypatch.setattr(fire.simulation, "statistics", lambda: stats)
        drawn.clear()
        ui._draw_simulation_bar(screen)
        texts = [text for text, _ in drawn]
        assert ("Extinguished" if started else "Ready") in texts and not any("…" in text for text in texts)
        rects = [rect for _, rect in drawn] + [widget.rect for widget in ui.simulation_widgets]
        for i, rect in enumerate(rects):
            assert bar.contains(rect), texts
            assert rect.collidelist(rects[i + 1:]) == -1, texts
    fire.reset()
    app._apply_size()


def test_common_windows_lose_no_map_size_to_the_bar():
    """The bar uses the margin that a fitted map (3:2) leaves free anyway."""
    for size in (MIN_WINDOW, (1366, 768), (1600, 900), (1920, 1080)):
        view = compute_layout(*size).viewport
        assert (view.width - 24) / 60 <= (view.height - 24) / 40


def test_tooltips_appear_above_the_bar_and_inside_the_window(app, monkeypatch):
    ui, boxes = app.interface, []
    original = interface_module.draw_box
    monkeypatch.setattr(interface_module, "draw_box", lambda surface, rect, *args: (boxes.append(pygame.Rect(rect)),
                                                                                    original(surface, rect, *args)))
    for widget in ui.simulation_widgets:
        move(app, widget.rect.center)
        app.step(0.5)
        boxes.clear()
        ui._draw_tooltip(app.screen)
        assert widget.tooltip and len(boxes) == 1
        assert boxes[0].bottom < widget.rect.top and app.screen.get_rect().contains(boxes[0])


def test_bar_works_in_fullscreen_and_after_resizing(app):
    app.toggle_fullscreen()
    try:
        choose_speed(app, 2)
        click(app, app.interface.play.rect.center)
        assert app.state.fire.speed == 2 and not app.state.fire.paused
    finally:
        app.toggle_fullscreen()
    click(app, app.interface.play.rect.center)
    assert app.state.fire.paused
