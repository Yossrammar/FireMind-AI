"""The application can be started, drawn and shut down repeatedly in one process.

Regression: fonts were cached across pygame.quit(). The next session used freed
memory and Python ended with "Windows fatal exception: access violation".
"""

import os
import subprocess
import sys
from pathlib import Path

import pygame

from firemind.ui import theme

PROJECT = Path(__file__).parent.parent

SESSIONS = """
import pygame
from firemind.app import App
from firemind.world.map_config import MapConfig, MapSize

for session in range(4):
    app = App(seed=session)
    app._start_building(session, MapConfig(size=MapSize.SMALL))  # small maps keep the test short
    while app.progress is not None:
        app.step(1 / 60)
    app.state.select((3, 3))
    app.step(1 / 60)
    app.open_map_dialog()
    for frame in range(20):
        app.step(1 / 60)
    if session % 2:
        pygame.quit()     # as in test fixtures
    else:
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        app.run()         # normal shutdown of the application
    assert not pygame.font.get_init() and not pygame.display.get_init()
    try:
        app.step(1 / 60)  # using a closed application is an ordinary error, not a crash
    except pygame.error:
        pass
    else:
        raise AssertionError("a closed application must not run")
    print("session", session, "completed", flush=True)
"""


def test_repeated_sessions_in_one_process():
    """Runs in a separate process, so that a crash fails this test instead of ending pytest."""
    result = subprocess.run([sys.executable, "-X", "faulthandler", "-c", SESSIONS], cwd=PROJECT, timeout=120,
                            env=os.environ | {"SDL_VIDEODRIVER": "dummy"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("completed") == 4


def test_fonts_never_outlive_pygame():
    pygame.quit()  # start from a clean state, whatever ran before
    previous = None
    for session in range(5):
        pygame.font.init()
        current = theme.font(14)
        assert current is theme.font(14)  # cached during a session
        assert current is not previous    # but never taken from an earlier one
        assert current.size(f"Session {session}")[0] > 0
        previous = current
        del current
        pygame.quit()
        assert not theme._open_fonts


def test_text_can_be_drawn_in_every_session():
    for session in range(5):
        pygame.font.init()
        surface = pygame.Surface((300, 40))
        for i in range(50):
            theme.draw_text(surface, f"Session {session}, line {i}", (5, 20), max_width=60)
        theme.draw_text(surface, "cached text", (5, 20))
        assert pygame.transform.average_color(surface)[:3] != (0, 0, 0)
        pygame.quit()
