"""Flames, smoke, embers and light: decoration that must never influence the simulation."""

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.rendering import fire_effects
from firemind.rendering.fire_effects import LOWEST_QUALITY, MAX_EMBERS, MAX_FLAMES, MAX_SMOKE, FireEffects
from firemind.rendering.particles import ParticlePool
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.world.generator import generate_world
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
    running_app.reset_fire()
    running_app.renderer.effects.enabled = True
    running_app.step(0)
    return running_app


def open_display():
    """Images need a display. An existing one is kept, because the shared application draws on it."""
    if not pygame.display.get_init() or pygame.display.get_surface() is None:
        pygame.display.init()
        pygame.display.set_mode((50, 50))


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def ignite_many(app, count=6):
    cells = np.argwhere(np.isin(app.state.world.terrain, FOREST_TYPES))
    for row, col in cells[np.linspace(0, len(cells) - 1, count).astype(int)]:
        assert app.state.ignite(int(col), int(row))


def play(app, seconds, fps=60):
    for _ in range(round(seconds * fps)):
        app.step(1 / fps)


def picture(app) -> np.ndarray:
    """The map area. The water always shows the same phase, so only the fire can differ."""
    app.time, app.mouse = 0.0, (-1, -1)
    app.step(0)
    return pygame.surfarray.array3d(app.screen.subsurface(app.interface.layout.viewport))


# --- Independence from the simulation -----------------------------------------------------

def test_simulation_is_identical_with_and_without_effects(app):
    def run(enabled):
        app.reset_fire()
        app.renderer.effects.enabled = enabled
        ignite_many(app)
        app.toggle_simulation()
        history = []
        for _ in range(60 * 6):
            app.step(1 / 60)
            simulation = app.state.fire.simulation
            history.append((simulation.tick, simulation.state.tobytes(), simulation.ticks_in_state.tobytes(),
                            simulation.damage.heat.tobytes()))
        return history, simulation._random.bit_generator.state

    with_effects, random_with = run(True)
    assert app.renderer.effects.smoke.is_alive(app.renderer.effects.time).any()
    without, random_without = run(False)
    assert with_effects == without
    assert random_with == random_without  # not a single simulation random number was used


def test_effects_only_read_the_simulation():
    open_display()
    world = generate_world(8, MapConfig(size=MapSize.SMALL))
    simulation, reference = FireSimulation.for_world(world), FireSimulation.for_world(world)
    effects = FireEffects(world)
    row, col = np.argwhere(np.isin(world.terrain, FOREST_TYPES))[40]
    for fire in (simulation, reference):
        fire.ignite(int(col), int(row))
    for _ in range(60):
        simulation.step()
        reference.step()
        effects.update(0.2, simulation)
        assert np.array_equal(simulation.state, reference.state)
        assert np.array_equal(simulation.ticks_in_state, reference.ticks_in_state)


# --- Following the fire states ---------------------------------------------------------------

def forced(app, state, ticks=0):
    """Show one forest cell in a given state and return its flame and coal strength."""
    simulation, effects = app.state.fire.simulation, app.renderer.effects
    row, col = np.argwhere(app.state.world.terrain == Terrain.DENSE_FOREST)[100]
    simulation.state[row, col], simulation.ticks_in_state[row, col] = state, ticks
    simulation.version += 1
    effects.update(2.0, simulation)
    return effects.flame[row, col], effects.coals[row, col]


def test_strength_of_flames_and_coals_in_every_state(app):
    igniting, _ = forced(app, FireState.IGNITING)
    burning, _ = forced(app, FireState.BURNING, 3)
    dying, hot = forced(app, FireState.SMOLDERING, 1)
    flame, coals = forced(app, FireState.BURNED)
    assert 0 < dying < igniting < burning <= 1
    assert hot > 0.5
    assert flame == coals == 0


@pytest.mark.parametrize("seed", [3, 8, 21])
def test_flames_never_stand_on_non_flammable_ground(seed):
    open_display()
    world = generate_world(seed, MapConfig(rivers=2, roads=2, villages=2, rock_density=12))
    effects = FireEffects(world)
    burnable = np.isin(world.terrain, (Terrain.GRASS, Terrain.BUSH, *FOREST_TYPES))
    assert np.array_equal(effects.fuel > 0, burnable)
    rows, cols = np.nonzero(burnable)
    for number in range(fire_effects.FLAMES_PER_CELL):
        x, y = cols + effects._dx[rows, cols, number], rows + effects._dy[rows, cols, number]
        assert (x >= 0).all() and (y >= 0).all() and (x < world.cols).all() and (y < world.rows).all()
        assert burnable[y.astype(int), x.astype(int)].all()


def test_denser_vegetation_burns_stronger(app):
    fuel, terrain = app.renderer.effects.fuel, app.state.world.terrain
    levels = [fuel[terrain == t][0] for t in (Terrain.GRASS, Terrain.BUSH, Terrain.SPARSE_FOREST, Terrain.DENSE_FOREST)]
    assert levels == sorted(levels) and levels[0] > 0


def test_neighbouring_flames_differ(app):
    effects = app.renderer.effects
    for values in (effects._dx, effects._phase, effects._speed, effects._size):
        assert len(np.unique(values.round(6))) > values.size * 0.3
    assert len(np.unique(effects._variant)) > 10


# --- Time ---------------------------------------------------------------------------------------

def test_everything_stands_still_while_paused(app):
    ignite_many(app)
    app.toggle_simulation()
    play(app, 2)
    app.toggle_simulation()
    play(app, 0.5)  # the ash of the last tick is completed during the next frames
    first = picture(app)
    play(app, 1)
    assert np.array_equal(picture(app), first)


def test_a_cell_ignited_while_paused_is_visible_at_once(app):
    clean = picture(app)
    ignite_many(app, 3)
    assert (picture(app) != clean).any()
    assert app.state.fire.simulation.tick == 0


@pytest.mark.parametrize("fps", [15, 30, 144])
def test_animation_does_not_depend_on_the_frame_rate(fps):
    open_display()
    world = generate_world(8, MapConfig(size=MapSize.SMALL))
    simulation = FireSimulation.for_world(world)
    for row, col in np.argwhere(np.isin(world.terrain, FOREST_TYPES))[::30]:
        simulation.ignite(int(col), int(row))

    def run(fps):
        effects = FireEffects(world)
        for _ in range(fps * 3):
            effects.update(1 / fps, simulation)
        return effects

    reference, other = run(60), run(fps)
    assert np.allclose(reference.flame, other.flame)
    for a, b in ((reference.smoke, other.smoke), (reference.embers, other.embers)):
        assert a.is_alive(2.99).sum() > 5
        for one, two in zip(a.positions(2.99), b.positions(2.99)):
            assert np.allclose(one, two, atol=1e-3)


# --- Reset ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["key", "button"])
def test_reset_removes_every_trace(app, method):
    clean = picture(app)
    ignite_many(app)
    app.toggle_simulation()
    play(app, 5)
    assert (picture(app) != clean).any()
    app.reset_fire() if method == "key" else app.reset_map()
    app.state.select(None)
    app.camera.fit(animate=False)
    assert np.array_equal(picture(app), clean)
    effects = app.renderer.effects
    assert not effects.smoke.is_alive(effects.time).any() and not effects.embers.is_alive(effects.time).any()


def test_smoke_disappears_after_the_fire_is_out(app):
    simulation, effects = app.state.fire.simulation, app.renderer.effects
    ignite_many(app, 2)
    for _ in range(12):
        app.step_simulation()
    simulation.state[np.isin(simulation.state, (1, 2, 3))] = FireState.BURNED  # the fire ends now
    simulation.version += 1
    assert app.state.fire.paused and effects.smoke.is_alive(effects.time).any()
    play(app, 6)
    assert not effects.smoke.is_alive(effects.time).any() and not effects.flame.any()


def test_new_map_starts_without_effects(app):
    ignite_many(app)
    app.toggle_simulation()
    play(app, 1)
    old = app.renderer.effects
    app.generate_map(8, MapConfig())
    finish(app)
    effects = app.renderer.effects
    assert effects is not old and not effects.flame.any() and not effects.smoke.is_alive(0).any()


# --- Budgets, load and camera ---------------------------------------------------------------------------

def test_particle_pool_never_exceeds_its_capacity():
    pool = ParticlePool(10)
    table = np.ones((7, 10))
    assert pool.add(0.0, table, np.zeros(7, int)) == 7
    assert pool.add(0.5, table, np.zeros(7, int)) == 3  # only three places left
    assert pool.add(0.9, table, np.zeros(7, int)) == 0
    assert pool.add(1.2, table, np.zeros(7, int)) == 7  # the first ones have expired
    assert len(pool.data) == 10


def test_budgets_hold_for_a_very_large_fire(app):
    simulation, effects = app.state.fire.simulation, app.renderer.effects
    simulation.state[simulation.state == FireState.UNBURNED] = FireState.BURNING
    simulation.version += 1
    effects.quality = 1.0
    for _ in range(150):
        effects.update(1 / 30, simulation)
    flames = effects._arrange_flames(app.camera)
    assert 300 < len(flames) <= MAX_FLAMES * 1.05
    assert 50 < effects.smoke.is_alive(effects.time).sum() <= MAX_SMOKE
    assert 50 < effects.embers.is_alive(effects.time).sum() <= MAX_EMBERS
    effects.quality = LOWEST_QUALITY
    assert len(effects._arrange_flames(app.camera)) < 0.6 * len(flames)


def test_quality_follows_the_measured_time(app):
    effects = app.renderer.effects
    effects.quality = 1.0
    for _ in range(400):
        effects._adjust_quality(30)
    assert effects.quality == LOWEST_QUALITY
    for _ in range(600):
        effects._adjust_quality(1)
    assert effects.quality == 1.0


def test_flames_outside_the_view_are_not_drawn(app):
    ignite_many(app, 12)
    for _ in range(5):
        app.step_simulation()
    app.step(0)
    effects, camera = app.renderer.effects, app.camera
    everything = len(effects._arrange_flames(camera))
    camera.scale = camera._target_scale = 90
    camera._target_centre, camera.x, camera.y = None, 12, 10
    app.step(0)
    assert len(effects._arrange_flames(camera)) < everything
    left, top, width, height = camera.viewport
    for image, (x, y) in effects._arrange_flames(camera):
        assert left - 400 < x < left + width + 400 and top - 400 < y < top + height + 600


def test_flames_stay_on_their_cell_when_the_camera_changes(app):
    """The bright pixels of a single burning cell follow the cell through zoom, pan and resize."""
    simulation, effects, camera = app.state.fire.simulation, app.renderer.effects, app.camera
    row, col = next((r, c) for r, c in np.argwhere(app.state.world.terrain == Terrain.DENSE_FOREST)
                    if 12 < r < 28 and 15 < c < 45)
    simulation.state[row, col] = FireState.BURNING
    simulation.version += 1
    effects.update(0.5, simulation)
    for scale, dx, dy in ((camera.min_scale, 0, 0), (40, 0, 0), (40, 3, -2), (80, 1, 1)):
        camera.scale = camera._target_scale = scale
        camera._target_centre, camera.x, camera.y = None, col + dx, row + dy
        camera._clamp()
        flames = effects._arrange_flames(camera)
        assert flames
        x0, y0 = camera.world_to_screen(col, row)
        for image, (x, y) in flames:
            foot = (x + image.get_width() / 2 - x0) / scale, (y + image.get_height() - y0) / scale
            assert -0.8 < foot[0] < 1.8 and -0.4 < foot[1] < 1.6
