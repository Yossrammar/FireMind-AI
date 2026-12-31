"""State, layout and a complete off-screen run of the application."""

import numpy as np
import pygame
import pytest

from firemind.app import App
from firemind.config import MIN_WINDOW
from firemind.state import AppState
from firemind.ui.layout import compute_layout
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapGenerationError, MapSize


def test_reset_restores_the_original_map():
    state = AppState(generate_world(42))
    original = state.world.terrain.copy()
    trees = state.statistics.trees
    state.select((3, 4))
    state.world.terrain[:] = 0
    state.world.tree_count[:] = 0
    state.reset_world()
    assert state.world.seed == 42
    assert np.array_equal(state.world.terrain, original)
    assert state.statistics.trees == trees
    assert state.selected is None


def test_selection_outside_the_map_is_rejected(one_world):
    with pytest.raises(IndexError):
        AppState(one_world).select((60, 0))


@pytest.mark.parametrize("size", [MIN_WINDOW, (1366, 768), (1600, 900), (1920, 1080), (2560, 1440), (400, 300)])
def test_layout_areas_do_not_overlap(size):
    layout = compute_layout(*size)
    areas = [layout.top, layout.left, layout.viewport, layout.simulation, layout.right, layout.status]
    for i, area in enumerate(areas):
        assert area.collidelist(areas[i + 1:]) == -1
    window = layout.top.unionall(areas)
    assert sum(a.width * a.height for a in areas) == window.width * window.height
    assert layout.viewport.width > layout.left.width + layout.right.width


@pytest.fixture(scope="module")
def app():
    application = App(seed=42)
    finish_building(application)
    yield application
    pygame.quit()


def finish_building(app):
    for _ in range(100):
        app.step(1 / 60)
        if app.progress is None:
            return
    pytest.fail("the map was never completed")


def click(app, position):
    for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
        pygame.event.post(pygame.event.Event(kind, pos=position, button=1))
    app.step(1 / 60)


def test_cards_and_widgets_fit_at_every_size(app):
    ui = app.interface
    for size in (MIN_WINDOW, (1366, 768), (1920, 1080)):
        ui.resize(*size)
        left = [ui.controls_card, ui.legend_card] + ([ui.shortcut_card] if ui.show_shortcuts else []) + [ui.tools_card]
        for panel, cards in ((ui.layout.left, left),
                             (ui.layout.right, [ui.cell_card, ui.stats_card, ui.seed_card])):
            assert all(panel.contains(card) for card in cards)
            assert all(a.bottom < b.top for a, b in zip(cards, cards[1:]))
        for i, widget in enumerate(ui.widgets):
            assert widget.rect.collidelist([w.rect for w in ui.widgets[i + 1:]]) == -1
    app._apply_size()


def test_click_selects_the_cell_under_the_cursor(app):
    x, y = app.camera.world_to_screen(10.5, 7.5)
    click(app, (round(x), round(y)))
    assert app.state.selected == (10, 7)


def test_dragging_pans_without_selecting(app):
    app.state.select(None)
    app.camera.reset(animate=False)
    app.camera.zoom_by(3)
    for _ in range(120):
        app.camera.update(1 / 60)
    x, y = app.interface.layout.viewport.center
    before = app.camera.x
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(x + 72, y), rel=(72, 0), buttons=(1, 0, 0)))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x + 72, y), button=1))
    app.step(1 / 60)
    assert app.camera.x == pytest.approx(before - 72 / app.camera.scale)
    assert app.state.selected is None


def test_buttons_work(app):
    ui = app.interface
    assert app.state.show_grid is False  # disabled by default
    click(app, ui.grid.rect.center)
    assert app.state.show_grid is True
    click(app, ui.fit.rect.center)
    for _ in range(200):
        app.camera.update(1 / 60)
    assert app.camera.scale == pytest.approx(app.camera.min_scale)

    app.state.select((1, 1))
    click(app, ui.reset.rect.center)
    assert app.state.world.seed == 42 and app.state.selected is None

    click(app, ui.random_map.rect.center)  # instant generation without a dialog
    assert not app.dialog.is_open
    finish_building(app)
    assert app.state.world.seed != 42
    assert app.state.world.config == MapConfig()


# --- "New Map" dialog -------------------------------------------------------------

@pytest.fixture
def dialog(app):
    click(app, app.interface.new_map.rect.center)
    assert app.dialog.is_open
    yield app.dialog
    app.dialog.close()


def press_key(app, key):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode="", mod=0, scancode=0))
    app.step(1 / 60)


@pytest.mark.parametrize("cancel", ["button", "escape"])
def test_cancel_keeps_the_current_map(app, dialog, cancel):
    world, renderer = app.state.world, app.renderer
    click(app, dialog.randomize.rect.center)
    if cancel == "button":
        click(app, dialog.cancel.rect.center)
    else:
        press_key(app, pygame.K_ESCAPE)
    assert not dialog.is_open and app.progress is None
    assert app.state.world is world and app.renderer is renderer


def test_randomize_and_defaults_only_change_the_dialog(app, dialog):
    world = app.state.world
    for _ in range(3):  # three identical random results are practically impossible
        click(app, dialog.randomize.rect.center)
    assert dialog.config != MapConfig() and dialog.seed.text
    assert not dialog.config.problems()
    click(app, dialog.restore.rect.center)
    assert dialog.config == MapConfig() and dialog.seed.text == ""
    assert app.state.world is world and app.progress is None


def test_open_dialog_blocks_the_map_and_the_panels(app, dialog):
    app.state.select(None)
    before = (app.camera.x, app.camera.y, app.camera.scale, app.state.show_grid)
    x, y = app.interface.layout.viewport.left + 40, app.interface.layout.viewport.centery
    click(app, (x, y))
    click(app, app.interface.grid.rect.center)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x, y), button=1))
    pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, pos=(x + 90, y), rel=(90, 0), buttons=(1, 0, 0)))
    pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=3, precise_x=0.0, precise_y=3.0))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(x + 90, y), button=1))
    press_key(app, pygame.K_g)
    assert (app.camera.x, app.camera.y, app.camera.scale, app.state.show_grid) == before
    assert app.state.selected is None and app.hovered_cell is None


def test_invalid_settings_disable_generation(app, dialog):
    world = app.state.world
    dialog._set("forest_density", 90)
    dialog._set("rock_density", 30)
    app.step(1 / 60)
    assert "100%" in dialog.message and not dialog.generate.enabled
    click(app, dialog.generate.rect.center)
    press_key(app, pygame.K_RETURN)
    assert dialog.is_open and app.progress is None and app.state.world is world


def test_text_fields_accept_only_valid_characters(app, dialog):
    click(app, dialog.seed.rect.center)
    pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text="12a-3 4567890123"))
    app.step(1 / 60)
    assert dialog.seed.text == "123456789"  # digits only, limited length
    press_key(app, pygame.K_BACKSPACE)
    assert dialog.seed.text == "12345678"
    press_key(app, pygame.K_TAB)
    dialog.handle(pygame.event.Event(pygame.TEXTINPUT, text="x" * 100))
    assert dialog.name.focused and not dialog.config.problems()


def test_dialog_fits_and_scrolls_at_every_size(app, dialog):
    for width, height in (MIN_WINDOW, (1366, 768), (1920, 1080), (800, 420)):
        dialog.resize(width, height)
        assert pygame.Rect(0, 0, width, height).contains(dialog.rect)
        assert all(dialog.rect.contains(widget.rect) for widget in dialog.footer_widgets)
        dialog.scroll = 10_000
        dialog._place_widgets()
        assert dialog.scroll == dialog.max_scroll
        assert dialog.body.contains(dialog.body_widgets[-1].rect)  # the last row can be reached
        for i, widget in enumerate(dialog.body_widgets):
            assert widget.rect.collidelist([w.rect for w in dialog.body_widgets[i + 1:]]) == -1
    dialog.resize(*MIN_WINDOW)
    assert dialog.max_scroll == 0  # no scrolling needed at the smallest supported window
    app._apply_size()


def test_generate_uses_the_settings_and_reset_keeps_them(app, dialog):
    dialog.name.set_text("  Test Valley ")
    dialog.seed.set_text("77")
    for field, value in (("size", MapSize.SMALL), ("villages", 2), ("rivers", 0), ("roads", 3)):
        dialog._set(field, value)
    config = dialog.config
    click(app, dialog.generate.rect.center)
    finish_building(app)
    world = app.state.world
    assert (world.seed, world.name, world.config) == (77, "Test Valley", config)
    assert (app.camera.cols, app.camera.rows) == (world.cols, world.rows) == (40, 30)
    assert app.camera.scale == pytest.approx(app.camera.min_scale)

    terrain = world.terrain.copy()
    world.terrain[:] = 0
    app.reset_map()
    assert app.state.world.config == config and app.state.world.name == "Test Valley"
    assert np.array_equal(app.state.world.terrain, terrain)


def test_failed_generation_keeps_the_map_and_explains_why(app, monkeypatch):
    def fail(seed, config):
        raise MapGenerationError("No room for the villages.")

    world = app.state.world
    monkeypatch.setattr("firemind.app.generate_world", fail)
    app.generate_map(5, MapConfig(villages=3))
    finish_building(app)
    assert app.state.world is world
    assert app.dialog.is_open and app.dialog.message == "No room for the villages."
    assert app.dialog.config.villages == 3 and app.dialog.seed.text == "5"
    app.dialog.close()


def test_quit_event_stops_the_loop(app):
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    app.step(1 / 60)
    assert app.running is False
