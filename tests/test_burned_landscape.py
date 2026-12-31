"""Burned forests, scorched ground and ruins: permanent until reset, never wider than the fire."""

import gc
import weakref

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.rendering import burned_landscape as landscape_module
from firemind.rendering.burned_landscape import (BLACKENED, BLOCK, BROWNED, BURNED, COLLAPSING, GLOWING_REMAINS, HEALTHY,
                                                 IGNITED, cell_random, visual_stages)
from firemind.rendering.burned_sprites import burned_sprites
from firemind.rendering.scaling import rescale_part
from firemind.rendering.sprites import sprite_library
from firemind.rendering.world_renderer import LEVELS, PX, WorldRenderer
from firemind.simulation.damage import HouseStatus
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import distance_field

EVERYWHERE = pygame.Rect(0, 0, 200, 200)
PLANTS = (Terrain.GRASS, Terrain.BUSH, *FOREST_TYPES)


def build(seed=8, **settings) -> WorldRenderer:
    if not pygame.display.get_init() or pygame.display.get_surface() is None:
        pygame.display.init()
        pygame.display.set_mode((50, 50))
    world = generate_world(seed, MapConfig(**({"size": MapSize.SMALL} | settings)))
    renderer = WorldRenderer(world, sprite_library(world.config.environment))
    list(renderer.build())
    return renderer


@pytest.fixture(scope="module")
def shared_renderer():
    return build()


@pytest.fixture
def renderer(shared_renderer):
    """The small test map in its healthy condition."""
    show(shared_renderer, FireSimulation.for_world(shared_renderer.world))
    return shared_renderer


def show(renderer, simulation, paused=True) -> None:
    """Paint everything that the simulation has changed, in all sizes."""
    landscape = renderer.landscape
    landscape.update(simulation, EVERYWHERE, paused)
    while landscape._waiting:
        landscape.update(simulation, EVERYWHERE, paused)
    for cell in LEVELS:
        landscape.bring_up_to_date(cell)


def pixels(surface) -> np.ndarray:
    """[y, x, rgb]"""
    return pygame.surfarray.array3d(surface).swapaxes(0, 1)


def burn_everything(renderer) -> FireSimulation:
    simulation = FireSimulation.for_world(renderer.world)
    simulation.state[simulation.state == FireState.UNBURNED] = FireState.BURNED
    simulation.damage.heat[:] = simulation.damage.strength
    simulation.version += 1
    show(renderer, simulation)
    return simulation


def cell_pixels(image: np.ndarray, row: int, col: int) -> np.ndarray:
    return image[row * PX:(row + 1) * PX, col * PX:(col + 1) * PX]


def enlarge(cells: np.ndarray) -> np.ndarray:
    return cells.repeat(PX, axis=0).repeat(PX, axis=1)


def grown(cells: np.ndarray, distance: int) -> np.ndarray:
    return landscape_module.grown(cells, distance)


# --- What burned land looks like -------------------------------------------------------------

def test_burned_vegetation_is_no_longer_green(renderer):
    terrain = renderer.world.terrain
    before = pixels(renderer.levels[PX]).astype(int)
    burn_everything(renderer)
    after = pixels(renderer.levels[PX]).astype(int)
    for kind in FOREST_TYPES:
        inner = enlarge(~grown(terrain != kind, 1))  # without the influence of other terrain
        green_before = (before[inner][:, 1] - before[inner][:, 0]).mean()
        green_after = (after[inner][:, 1] - after[inner][:, 0]).mean()
        assert green_before > 5 > 0 > green_after
        assert (after[inner][:, 1] > after[inner][:, 0] + 12).mean() < 0.001  # no green leaf is left


def test_terrain_types_stay_distinguishable_and_never_become_black(renderer):
    burn_everything(renderer)
    image, terrain = pixels(renderer.levels[PX]).mean(axis=2), renderer.world.terrain
    dense, sparse, grass = (image[enlarge(terrain == kind)].mean()
                            for kind in (Terrain.DENSE_FOREST, Terrain.SPARSE_FOREST, Terrain.GRASS))
    assert 35 < dense < sparse < grass < 110


def test_burned_ground_is_textured_and_does_not_repeat(renderer):
    burn_everything(renderer)
    image = pixels(renderer.levels[PX]).astype(int)
    cells = [cell_pixels(image, r, c) for r, c in np.argwhere(~grown(renderer.world.terrain != Terrain.GRASS, 1))[:40]]
    assert len(cells) > 10
    assert all(cell.std() > 6 for cell in cells)
    assert min(np.abs(a - b).mean() for i, a in enumerate(cells) for b in cells[:i]) > 4


def test_no_step_at_the_borders_of_the_cells(renderer):
    """Neighbouring pixels differ across a cell border as much as anywhere else."""
    burn_everything(renderer)
    image = pixels(renderer.levels[PX]).astype(int)
    for axis in (0, 1):
        steps = np.abs(np.diff(image, axis=axis)).mean(axis=(1 - axis, 2))
        at_border = steps[PX - 1::PX]
        at_block = steps[BLOCK * PX - 1::BLOCK * PX]
        assert at_border.mean() < steps.mean() * 1.10
        assert at_block.mean() < steps.mean() * 1.15


def test_every_tree_keeps_its_place(renderer):
    landscape = renderer.landscape
    burn_everything(renderer)
    objects = {id(item): item for items in landscape._objects_in.values() for item in items}.values()
    trees = [item for item in objects if item.kind == "tree"]
    assert len(trees) == len(renderer.world.trees)
    used = set()
    for tree in trees:
        [(image, (left, top))] = landscape._pictures(tree)
        assert image is tree.burned
        assert abs(left + image.get_width() / 2 - tree.x * PX) <= 1 and abs(top + image.get_height() / 2 - tree.y * PX) <= 1
        used.add(id(image))
    assert len(used) > 20  # many different dead trees
    assert any(tree.log for tree in trees)  # and some have fallen


def test_dead_trees_are_never_cut_off_by_their_image():
    for images in burned_sprites().snags.values():
        for image in images:
            alpha = pygame.surfarray.array_alpha(image)
            assert (alpha > 0).any()
            assert image.get_height() <= 2 * PX and image.get_width() <= 2 * PX


# --- Protected objects -----------------------------------------------------------------------------

@pytest.mark.parametrize("seed, settings", [(8, {}), (3, {"rivers": 2, "roads": 2, "size": MapSize.MEDIUM})])
def test_roads_water_and_bridges_are_untouched(seed, settings):
    renderer = build(seed, **settings)
    world = renderer.world
    before = pixels(renderer.levels[PX])
    burn_everything(renderer)
    same = (pixels(renderer.levels[PX]) == before).all(axis=2)
    # Plants and houses lose their shadows, which may reach the road. Look only where none is near.
    objects = np.isin(world.terrain, (Terrain.BUSH, Terrain.BUILDING, *FOREST_TYPES))
    clear = enlarge(~grown(objects, 1))
    road, river = (distance_field(paths, world.cols, world.rows, 16).repeat(4, 0).repeat(4, 1)
                   for paths in (world.roads, world.rivers))
    for name, field in (("road", road), ("water", river)):
        area = clear & (field > 0.25)
        assert area.sum() > 5000, name
        assert same[area].all(), name
    y, x = (np.mgrid[0:same.shape[0], 0:same.shape[1]] + 0.5) / PX
    deck = np.zeros_like(same)
    for (ax, ay), (bx, by) in world.bridges:
        length = np.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / length, (by - ay) / length
        along, across = (x - ax) * ux + (y - ay) * uy, (x - ax) * uy - (y - ay) * ux
        deck |= (along > 0) & (along < length) & (np.abs(across) < 0.8)
    assert (deck & clear).any() and same[deck & clear].all()


def test_no_log_lies_on_a_road_or_in_the_water(renderer):
    landscape, world = renderer.landscape, renderer.world
    logs = {id(log) for log in burned_sprites().logs}
    paths = [distance_field(group, world.cols, world.rows, 8) for group in (world.roads, world.rivers)]
    found = 0
    for image, left, top, *_ in {entry for debris in landscape._debris_in.values() for entry in debris}:
        if id(image) in logs:
            x, y = np.nonzero(pygame.surfarray.array_alpha(image) > 0)
            for field in paths:
                assert field[(y + top) // 8, (x + left) // 8].max() < 0.1
            found += 1
    assert found > 20


def test_rocks_are_drawn_unchanged(renderer):
    landscape = renderer.landscape
    burn_everything(renderer)
    rocks = [item for items in landscape._objects_in.values() for item in items if item.kind == "rock"]
    assert rocks and all(landscape._pictures(rock)[0][0] is rock.image for rock in rocks)


def test_healthy_land_outside_the_fire_is_untouched(renderer):
    before = pixels(renderer.levels[PX])
    simulation = FireSimulation.for_world(renderer.world)
    row, col = np.argwhere(renderer.world.terrain == Terrain.DENSE_FOREST)[60]
    simulation.ignite(int(col), int(row))
    for _ in range(18):
        simulation.step()
    show(renderer, simulation)
    changed = (pixels(renderer.levels[PX]) != before).any(axis=2)
    burning = simulation.state != FireSimulation.for_world(renderer.world).state
    assert changed[enlarge(burning)].mean() > 0.8
    assert not changed[~enlarge(grown(burning, 2))].any()


# --- Houses --------------------------------------------------------------------------------------------

def test_houses_follow_their_damage_state(renderer):
    world, landscape = renderer.world, renderer.landscape
    before = pixels(renderer.levels[PX]).astype(int)
    simulation = FireSimulation.for_world(world)
    simulation.damage.heat[0] = 1
    simulation.damage.heat[1] = simulation.damage.strength
    simulation.version += 1
    show(renderer, simulation)
    assert landscape._status[:3] == [HouseStatus.DAMAGED, HouseStatus.DESTROYED, HouseStatus.INTACT]
    difference = np.abs(pixels(renderer.levels[PX]).astype(int) - before).max(axis=2)

    def share(house) -> float:
        return (difference[house.row * PX:(house.row + house.rows) * PX, house.col * PX:(house.col + house.cols) * PX] > 20).mean()

    damaged, destroyed, *others = [share(house) for house in world.houses]
    assert 0.08 < damaged < 0.7 < destroyed
    assert all(value == 0 for value in others)


def test_ruins_keep_size_and_place(renderer):
    for house in renderer.world.houses:
        images = renderer.landscape._damaged_houses[house]
        size = house.cols * PX, house.rows * PX
        damaged, ruin = images[HouseStatus.DAMAGED], images[HouseStatus.DESTROYED]
        assert damaged.get_size() == ruin.get_size() == size
        alpha = pygame.surfarray.array_alpha(ruin) > 128
        assert alpha[size[0] // 5:-size[0] // 5, size[1] // 5:-size[1] // 5].all()  # the footprint is filled
        assert pygame.surfarray.array3d(ruin).mean() < 110


# --- Progress ------------------------------------------------------------------------------------------------

def test_visual_stages_follow_the_fire_states(renderer):
    simulation = FireSimulation.for_world(renderer.world)
    p = simulation.parameters
    row, col = np.argwhere(renderer.world.terrain == Terrain.DENSE_FOREST)[60]
    expected = [(FireState.UNBURNED, 0, HEALTHY), (FireState.IGNITING, 0, IGNITED), (FireState.BURNING, 0, BROWNED),
                (FireState.BURNING, p.burning_ticks - 1, BLACKENED), (FireState.SMOLDERING, 0, COLLAPSING),
                (FireState.SMOLDERING, p.smoldering_ticks - 1, GLOWING_REMAINS), (FireState.BURNED, 0, BURNED)]
    brightness = []
    for state, ticks, stage in expected:
        simulation.state[row, col], simulation.ticks_in_state[row, col] = state, ticks
        simulation.version += 1
        assert visual_stages(simulation)[row, col] == stage
        show(renderer, simulation)
        brightness.append(cell_pixels(pixels(renderer.levels[PX]), row, col).mean())
    assert brightness[0] > brightness[1] > brightness[2] > brightness[3]


def test_picture_does_not_depend_on_the_way_it_was_painted(renderer):
    """Following a fire tick by tick and seeing only its result lead to the same landscape."""
    simulation = FireSimulation.for_world(renderer.world)
    for row, col in np.argwhere(np.isin(renderer.world.terrain, FOREST_TYPES))[::90]:
        simulation.ignite(int(col), int(row))
    for _ in range(25):
        simulation.step()
        renderer.landscape.update(simulation, EVERYWHERE, False)
    show(renderer, simulation, paused=False)
    slowly = {cell: pixels(renderer.levels[cell]) for cell in LEVELS}
    show(renderer, FireSimulation.for_world(renderer.world))
    show(renderer, simulation)
    for cell in LEVELS:
        assert np.array_equal(pixels(renderer.levels[cell]), slowly[cell])


def test_same_map_burns_to_the_same_picture(renderer):
    burn_everything(renderer)
    other = build()
    burn_everything(other)
    assert np.array_equal(pixels(other.levels[PX]), pixels(renderer.levels[PX]))


def test_cell_random_is_repeatable_and_even():
    cols, rows = np.meshgrid(np.arange(100), np.arange(100))
    values = cell_random(8, cols, rows, 1)
    assert np.array_equal(values, cell_random(8, cols, rows, 1))
    assert 0 <= values.min() and values.max() < 1 and abs(values.mean() - 0.5) < 0.02
    for other in (cell_random(9, cols, rows, 1), cell_random(8, cols, rows, 2), values.T, np.roll(values, 1, 1)):
        assert abs(np.corrcoef(values.ravel(), other.ravel())[0, 1]) < 0.05


def test_simulation_is_not_influenced(renderer):
    watched, alone = (FireSimulation.for_world(renderer.world) for _ in range(2))
    row, col = np.argwhere(renderer.world.terrain == Terrain.DENSE_FOREST)[60]
    for simulation in (watched, alone):
        simulation.ignite(int(col), int(row))
    for _ in range(40):
        watched.step()
        alone.step()
        renderer.landscape.update(watched, EVERYWHERE, False)
    assert np.array_equal(watched.state, alone.state) and np.array_equal(watched.damage.heat, alone.damage.heat)
    assert watched._random.bit_generator.state == alone._random.bit_generator.state


# --- Reset, caches and views --------------------------------------------------------------------------------------

def test_reset_restores_every_pixel_after_more_than_2000_burned_cells():
    renderer = build(size=MapSize.LARGE)
    world = renderer.world
    before = {cell: pygame.image.tobytes(renderer.levels[cell], "RGB") for cell in LEVELS}
    simulation = FireSimulation.for_world(world)
    for row, col in np.argwhere(np.isin(world.terrain, FOREST_TYPES))[::150]:
        simulation.ignite(int(col), int(row))
    while simulation.is_active:
        simulation.step()
    assert np.count_nonzero(simulation.state == FireState.BURNED) > 2000
    show(renderer, simulation)
    assert all(pygame.image.tobytes(renderer.levels[cell], "RGB") != before[cell] for cell in LEVELS)
    simulation.reset()
    show(renderer, simulation)
    for cell in LEVELS:
        assert pygame.image.tobytes(renderer.levels[cell], "RGB") == before[cell]


@pytest.mark.parametrize("source_size, target_size", [((960, 640), (871, 581)), ((1440, 960), (1377, 918)),
                                                      ((640, 480), (911, 683)), ((640, 480), (640, 480))])
def test_partly_scaled_views_match_completely_scaled_ones(source_size, target_size):
    rng = np.random.default_rng(1)
    cells = rng.integers(0, 255, (source_size[0] // 8, source_size[1] // 8, 3), dtype=np.uint8)
    source = pygame.transform.smoothscale(pygame.surfarray.make_surface(cells), source_size).convert(32)
    target = pygame.transform.smoothscale(source, target_size)
    for x, y in ((80, 80), (320, 160), (0, 0), (source_size[0] - 80, source_size[1] - 80)):
        source.fill((200, 30, 60), (x + 20, y + 25, 30, 30))
        rescale_part(source, target, pygame.Rect(x, y, 80, 80))
    expected = pixels(pygame.transform.smoothscale(source, target_size)).astype(int)
    difference = np.abs(pixels(target).astype(int) - expected)
    assert difference.mean() < 0.3 and difference.max() <= 12


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


@pytest.fixture(scope="module")
def app():
    application = App(seed=8)
    finish(application)
    yield application
    pygame.quit()


def view(app) -> np.ndarray:
    app.time, app.mouse = 0.0, (-1, -1)
    app.renderer.effects.enabled = False
    app.renderer.draw(app.screen, app.camera, 0.0, False, None, None, app.state.fire.simulation, True)
    return pygame.surfarray.array3d(app.screen.subsurface(app.interface.layout.viewport)).astype(int)


def test_view_stays_correct_during_fire_zoom_pan_and_reset(app):
    app.reset_fire()
    app.camera.fit(animate=False)
    for _ in range(30):
        app.step(1 / 60)
    clean = view(app)
    for row, col in np.argwhere(np.isin(app.state.world.terrain, FOREST_TYPES))[::200]:
        app.state.ignite(int(col), int(row))
    app.toggle_simulation()
    for number in range(240):
        if number in (90, 150):
            app.camera.zoom_by(1.7, app.interface.layout.viewport.center)
        if number > 200:
            app.camera.pan(5, 3)
        app.step(1 / 60)
    app.toggle_simulation()
    for _ in range(40):
        view(app)
    cell, part = app.renderer._view_source
    shown = app.renderer._view
    complete = pygame.transform.smoothscale(app.renderer.levels[cell].subsurface(part), shown.get_size())
    difference = np.abs(pixels(shown).astype(int) - pixels(complete))
    assert difference.mean() < 0.3 and (difference > 20).mean() < 0.001
    app.reset_fire()
    app.camera.fit(animate=False)
    for _ in range(30):
        app.step(1 / 60)
    app.reset_fire()
    assert np.array_equal(view(app), clean)


def test_information_panel_shows_the_burned_cell(app):
    app.reset_fire()
    row, col = np.argwhere(app.state.world.terrain == Terrain.DENSE_FOREST)[60]
    cell = int(col), int(row)
    app.state.select(cell)
    app.step(0)
    healthy = pygame.surfarray.array3d(app.interface._thumbnail)
    app.state.ignite(*cell)
    for _ in range(20):
        app.step_simulation()
    app.step(0)
    assert (pygame.surfarray.array3d(app.interface._thumbnail) != healthy).mean() > 0.3
    app.reset_fire()
    app.step(0)
    assert np.array_equal(pygame.surfarray.array3d(app.interface._thumbnail), healthy)
    app.state.select(None)


def test_new_map_releases_the_old_landscape(app):
    old = weakref.ref(app.renderer.landscape)
    app.state.ignite(*map(int, np.argwhere(app.state.world.terrain == Terrain.DENSE_FOREST)[60][::-1]))
    app.step(1 / 60)
    app.generate_map(9, MapConfig())
    finish(app)
    gc.collect()
    assert old() is None
    assert not app.renderer.landscape._touched.any()


@pytest.mark.parametrize("size", list(MapSize))
def test_all_map_sizes_consist_of_whole_blocks(size):
    assert size.cols % BLOCK == size.rows % BLOCK == 0


def test_only_changed_blocks_are_painted(renderer, monkeypatch):
    painted = []
    paint = type(renderer.landscape)._paint
    monkeypatch.setattr(type(renderer.landscape), "_paint", lambda self, block: (painted.append(block), paint(self, block)))
    simulation = FireSimulation.for_world(renderer.world)
    show(renderer, simulation)
    assert painted == []
    row, col = np.argwhere(renderer.world.terrain == Terrain.DENSE_FOREST)[60]
    simulation.ignite(int(col), int(row))
    show(renderer, simulation)
    assert 1 <= len(painted) <= 4
    show(renderer, simulation)
    assert len(painted) <= 4  # nothing new happened
