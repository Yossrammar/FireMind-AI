"""Environment presets: definitions, generated maps, colours and dialog behaviour."""

from dataclasses import replace

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.rendering.ground import paint_ground
from firemind.rendering.palettes import PALETTES
from firemind.rendering.sprites import sprite_library
from firemind.state import AppState
from firemind.world.environment import PRESETS, Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import (LIMITS, InvalidConfiguration, MapConfig, MapSize, Origin, preset_config,
                                       random_config)
from firemind.world.world_map import Species
from tests.test_map_config import check_world

# Ranges requested for each environment: field -> (lowest, highest) allowed value.
REQUIRED = {
    Environment.MEDITERRANEAN: {"forest_density": (50, 70)},
    Environment.DENSE: {"forest_density": (80, 90)},
    Environment.DRY: {"forest_density": (10, 25), "rivers": (0, 1)},
    Environment.ROCKY: {"forest_density": (30, 50)},
    Environment.RIVERSIDE: {"forest_density": (55, 75), "rivers": (2, 3)},
    Environment.RURAL: {"forest_density": (25, 45), "villages": (2, 3)},
    Environment.MIXED: {"forest_density": (45, 65)},
}


# --- Definitions --------------------------------------------------------------------

@pytest.mark.parametrize("environment", Environment)
def test_preset_values_are_valid(environment):
    settings = PRESETS[environment].settings
    assert set(settings) == set(LIMITS)
    for field, (low, value, high) in settings.items():
        assert LIMITS[field][0] <= low <= value <= high <= LIMITS[field][1]
    # Even the most extreme random choice must be possible.
    assert settings["forest_density"][2] + settings["rock_density"][2] <= 100
    for field, (low, high) in REQUIRED[environment].items():
        assert low <= settings[field][0] and settings[field][2] <= high


def test_presets_have_their_typical_character():
    values = {environment: PRESETS[environment].values for environment in Environment}
    mixed = values[Environment.MIXED]
    assert values[Environment.ROCKY]["rock_density"] > max(
        v["rock_density"] for e, v in values.items() if e is not Environment.ROCKY)
    assert values[Environment.RURAL]["roads"] > mixed["roads"]
    assert len({tuple(v.values()) for v in values.values()}) == len(Environment)


def test_default_map_is_the_mixed_woodland_preset():
    assert MapConfig() == preset_config(Environment.MIXED)
    assert MapConfig().environment_label == "Mixed Woodland"


@pytest.mark.parametrize("changes", [{"environment": "Jungle"}, {"origin": "Preset"}])
def test_unknown_environment_is_rejected(changes):
    config = replace(MapConfig(), **changes)
    with pytest.raises(InvalidConfiguration, match="environment"):
        generate_world(1, config)


# --- Generated maps ---------------------------------------------------------------------

@pytest.mark.parametrize("environment", Environment)
@pytest.mark.parametrize("size", MapSize)
def test_every_preset_works_at_every_size(environment, size):
    for seed in (3, 8):
        world = generate_world(seed, preset_config(environment, size))
        check_world(world)  # terrain rules, exact densities and statistics
        assert world.config.origin is Origin.PRESET


@pytest.mark.parametrize("environment", Environment)
def test_same_seed_and_preset_give_the_same_map(environment):
    first, second = (generate_world(21, preset_config(environment, MapSize.SMALL)) for _ in range(2))
    assert np.array_equal(first.terrain, second.terrain)
    assert (first.trees, first.bushes, first.rocks, first.houses) == \
        (second.trees, second.bushes, second.rocks, second.houses)


def test_environment_changes_the_distribution_of_plants():
    """Same seed and same numbers: only the natural distribution differs."""
    mixed = MapConfig(origin=Origin.CUSTOM)
    worlds = [generate_world(8, replace(mixed, environment=e)) for e in (Environment.MIXED, Environment.DRY)]
    assert not np.array_equal(worlds[0].terrain, worlds[1].terrain)
    spruces = [sum(tree.kind == Species.SPRUCE for tree in world.trees) for world in worlds]
    assert spruces[0] > 0 and spruces[1] == 0  # no spruces in dry grassland


@pytest.mark.parametrize("seed", range(20))
def test_random_choice_stays_typical_of_its_environment(seed):
    config = random_config()
    assert config.origin is Origin.RANDOM and config.problems() == []
    for field, (low, _, high) in PRESETS[config.environment].settings.items():
        assert low <= getattr(config, field) <= high


# --- Manual changes ------------------------------------------------------------------------

def test_changed_settings_become_custom_and_keep_the_environment():
    config = replace(preset_config(Environment.DENSE), villages=3)
    assert config.origin is Origin.CUSTOM and config.environment is Environment.DENSE
    assert config.environment_label == "Custom (Dense Forest)"
    check_world(generate_world(4, config))
    # Name and size are not part of a preset.
    assert replace(preset_config(Environment.DENSE), size=MapSize.LARGE, name="X").origin is Origin.PRESET


@pytest.mark.parametrize("config", [
    preset_config(Environment.ROCKY, MapSize.SMALL),
    replace(preset_config(Environment.RURAL, MapSize.SMALL), rivers=2, name="Farm"),
    replace(random_config(), size=MapSize.SMALL),
], ids=["preset", "custom", "random"])
def test_reset_restores_the_environment(config):
    state = AppState(generate_world(5, config))
    terrain, statistics = state.world.terrain.copy(), state.statistics
    state.world.terrain[:] = 0
    state.reset_world()
    assert state.world.config == config and state.world.config.origin is config.origin
    assert np.array_equal(state.world.terrain, terrain) and state.statistics == statistics


# --- Colours -----------------------------------------------------------------------------------

def test_every_environment_has_its_own_palette():
    assert set(PALETTES) == set(Environment)
    for palette in PALETTES.values():
        assert set(palette.canopy) == set(Species)
    assert sprite_library(Environment.DRY) is sprite_library(Environment.DRY)  # painted only once


def test_environments_look_different():
    """Paint the same map in every environment and compare the average ground and tree colours."""
    pygame.display.init()
    pygame.display.set_mode((10, 10))
    base = generate_world(8, MapConfig(size=MapSize.SMALL, origin=Origin.CUSTOM))
    looks = {}
    for environment in Environment:
        steps = paint_ground(replace(base, config=replace(base.config, environment=environment)))
        while True:
            try:
                next(steps)
            except StopIteration as finished:
                ground = pygame.surfarray.array3d(finished.value)[::4, ::4]
                break
        tree = sprite_library(environment).trees[Species.OAK, 1, 0]
        looks[environment] = np.concatenate((ground.mean(axis=(0, 1)), pygame.transform.average_color(tree)[:3]))
    environments = list(Environment)
    for i, first in enumerate(environments):
        for second in environments[i + 1:]:
            assert np.linalg.norm(looks[first] - looks[second]) > 8, (first, second)


# --- Dialog and scenario card --------------------------------------------------------------------

@pytest.fixture(scope="module")
def app():
    application = App(seed=42)
    finish(application)
    yield application
    pygame.quit()


def finish(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def click(app, position):
    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        pygame.event.post(pygame.event.Event(kind, pos=position, button=1))
    app.step(1 / 60)


def choose(app, choice):
    """Open the list with the mouse and click an option."""
    field = app.dialog.environment
    click(app, field.rect.center)
    assert field.is_open
    index = [value for value, _, _ in field.options].index(choice)
    area = field.list_rect(app.dialog.window)
    click(app, (area.centerx, area.top + 5 + field.ITEM * index + field.ITEM // 2))
    assert not field.is_open


@pytest.fixture
def dialog(app):
    app.open_map_dialog()
    yield app.dialog
    app.dialog.close()


@pytest.mark.parametrize("environment", Environment)
def test_choosing_a_preset_fills_the_controls(app, dialog, environment):
    world = app.state.world
    dialog._set("size", MapSize.LARGE)
    choose(app, environment)
    assert dialog.config == preset_config(environment, MapSize.LARGE)
    assert app.state.world is world and app.progress is None  # nothing is generated yet


def test_manual_change_shows_custom_and_keeps_the_landscape(app, dialog):
    choose(app, Environment.DRY)
    slider = dialog.sections[1][1][0].widgets[0]
    click(app, (slider.rect.right - 20, slider.rect.centery))
    assert dialog.config.forest_density > 25
    assert dialog._active_choice() is Origin.CUSTOM
    assert dialog.config.environment is Environment.DRY
    # The landscape can be changed on its own without touching the numbers.
    values = dialog.config.values
    click(app, dialog.landscape._segment(list(Environment).index(Environment.ROCKY)).center)
    assert dialog.config.environment is Environment.ROCKY and dialog.config.values == values


def test_custom_and_random_options(app, dialog):
    choose(app, Environment.RURAL)
    choose(app, Origin.CUSTOM)
    assert dialog.config.origin is Origin.CUSTOM
    assert dialog.config.values == PRESETS[Environment.RURAL].values
    choose(app, Origin.RANDOM)
    assert dialog.config.origin is Origin.RANDOM and not dialog.config.problems()
    click(app, dialog.restore.rect.center)
    assert dialog.config == MapConfig()


def test_escape_closes_the_list_before_the_dialog(app, dialog):
    click(app, dialog.environment.rect.center)
    dialog.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert dialog.is_open and not dialog.environment.is_open
    dialog.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert not dialog.is_open


def test_generated_environment_is_shown_and_survives_reset(app, dialog):
    dialog._set("size", MapSize.SMALL)
    choose(app, Environment.MEDITERRANEAN)
    dialog.seed.set_text("77")
    click(app, dialog.generate.rect.center)
    finish(app)
    config = app.state.world.config
    assert config == preset_config(Environment.MEDITERRANEAN, MapSize.SMALL)
    assert config.environment_label == "Mediterranean Forest"
    assert app.renderer.sprites is sprite_library(Environment.MEDITERRANEAN)
    app.reset_map()
    assert app.state.world.config == config


def test_copy_seed_button(app, monkeypatch):
    copied = []
    monkeypatch.setattr("firemind.app.copy_to_clipboard", lambda text: copied.append(text) or True)
    button = app.interface.copy_seed
    click(app, button.rect.center)
    app.step(1 / 60)
    assert copied == [str(app.state.world.seed)]
    assert button.icon_name == "check" and "copied" in app.status
    for _ in range(30):
        app.update(0.1)
    assert button.icon_name == "copy"  # the confirmation is brief
