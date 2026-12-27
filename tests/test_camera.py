"""Coordinate conversion, zoom anchoring and camera boundaries."""

import pytest

from firemind.camera import Camera
from firemind.config import MAX_CELL_PX

VIEWPORT = (240, 58, 1100, 800)


@pytest.fixture
def camera():
    return Camera(60, 40, VIEWPORT)


def settle(camera):
    for _ in range(300):
        camera.update(1 / 60)
    assert not camera.is_moving


@pytest.mark.parametrize("point", [(0, 0), (60, 40), (12.25, 33.5), (-3, 50)])
def test_world_and_screen_conversion_are_inverse(camera, point):
    camera.zoom_by(2.7, (500, 300))
    settle(camera)
    assert camera.screen_to_world(*camera.world_to_screen(*point)) == pytest.approx(point)


def test_screen_to_cell(camera):
    assert camera.screen_to_cell(*camera.world_to_screen(0.5, 0.5)) == (0, 0)
    assert camera.screen_to_cell(*camera.world_to_screen(59.5, 39.5)) == (59, 39)
    assert camera.screen_to_cell(*camera.world_to_screen(-0.1, 5)) is None
    assert camera.screen_to_cell(*camera.world_to_screen(60.1, 5)) is None
    assert camera.screen_to_cell(10, 300) is None  # over the left panel


def test_fit_shows_the_whole_map(camera):
    left, top, width, height = VIEWPORT
    x0, y0 = camera.world_to_screen(0, 0)
    x1, y1 = camera.world_to_screen(60, 40)
    assert left <= x0 and top <= y0 and x1 <= left + width and y1 <= top + height


def test_zoom_keeps_the_point_under_the_cursor(camera):
    cursor = (700, 420)
    before = camera.screen_to_world(*cursor)
    camera.zoom_by(3, cursor)
    for _ in range(300):  # must hold during the whole animation, not only at the end
        camera.update(1 / 60)
        assert camera.screen_to_world(*cursor) == pytest.approx(before, abs=1e-6)


def test_zoom_limits(camera):
    camera.zoom_by(1000)
    settle(camera)
    assert camera.scale == MAX_CELL_PX
    camera.zoom_by(0.0001)
    settle(camera)
    assert camera.scale == pytest.approx(camera.min_scale)


def test_panning_stops_at_the_map_border(camera):
    camera.zoom_by(4)
    settle(camera)
    camera.pan(1e6, 1e6)
    assert camera.screen_to_world(*VIEWPORT[:2]) == pytest.approx((-0.5, -0.5))
    camera.pan(-1e6, -1e6)
    assert camera.screen_to_world(VIEWPORT[0] + VIEWPORT[2], VIEWPORT[1] + VIEWPORT[3]) == pytest.approx((60.5, 40.5))


def test_reset_returns_to_full_zoom_at_the_centre(camera):
    camera.zoom_by(3, (300, 100))
    settle(camera)
    camera.reset()
    settle(camera)
    assert camera.zoom_percent == pytest.approx(100)
    assert (camera.x, camera.y) == (30, 20)


def test_fitted_map_stays_fitted_after_resize(camera):
    camera.set_viewport((224, 58, 640, 610))
    assert camera.scale == pytest.approx(camera.min_scale)


def test_animation_speed_does_not_depend_on_frame_rate():
    slow, fast = Camera(60, 40, VIEWPORT), Camera(60, 40, VIEWPORT)
    slow.zoom_by(2)
    fast.zoom_by(2)
    for _ in range(3):
        slow.update(1 / 30)
    for _ in range(12):
        fast.update(1 / 120)
    assert slow.scale == pytest.approx(fast.scale)
