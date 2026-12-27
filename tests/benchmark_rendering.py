"""Measures the drawing speed with about 100, 300 and 500 burning cells.

Not a test: pytest does not collect this file. It opens a real fullscreen window for about a minute:

    .\\.venv\\Scripts\\python.exe tests\\benchmark_rendering.py

The number of burning cells follows from real fires and cannot be fixed. Only frames in which it
is within 15 % of the target are counted. Every target is measured with several fires.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from firemind.app import App  # noqa: E402
from firemind.simulation.fire_state import FireState  # noqa: E402
from firemind.world.map_config import MapConfig, MapSize  # noqa: E402
from firemind.world.terrain import FOREST_TYPES  # noqa: E402

TARGETS = (100, 300, 500)
WANTED_FRAMES = 250
MOST_FIRES = 4


def finish_loading(app: App) -> None:
    while app.progress is not None:
        app.step(1 / 60)


def measure(app: App, target: int, frame_limit: int) -> tuple[np.ndarray, list[int], list[float]]:
    """Frame times in milliseconds, burning cells and detail level of all matching frames."""
    simulation, effects = app.state.fire.simulation, app.renderer.effects
    forest = np.argwhere(np.isin(app.state.world.terrain, FOREST_TYPES))
    times, burning, quality = [], [], []
    for fire in range(MOST_FIRES):
        app.reset_fire()
        starts = np.random.default_rng((target, fire)).choice(len(forest), max(2, target // 30), replace=False)
        for row, col in forest[starts]:
            app.state.ignite(int(col), int(row))
        while np.count_nonzero(simulation.state == FireState.BURNING) < 0.6 * target and simulation.tick < 100:
            app.step_simulation()  # skip the slow beginning without drawing it
        app.toggle_simulation()
        app.clock.tick()
        reached = False
        while not app.state.fire.paused:
            start = time.perf_counter()
            app.step(min(app.clock.tick(frame_limit) / 1000, 0.1))
            elapsed = (time.perf_counter() - start) * 1000
            count = np.count_nonzero(simulation.state == FireState.BURNING)
            if abs(count - target) <= 0.15 * target:
                times.append(elapsed)
                burning.append(count)
                quality.append(effects.quality)
                reached = True
            elif reached or count > target:
                break  # this fire has left the wanted range
        if len(times) >= WANTED_FRAMES:
            break
    app.reset_fire()
    return np.array(times), burning, quality


def main() -> None:
    app = App(seed=8)
    finish_loading(app)
    app.generate_map(8, MapConfig(size=MapSize.LARGE))
    finish_loading(app)
    app.toggle_fullscreen()
    app.step(1 / 60)
    print(f"Large map, {app.screen.get_width()} x {app.screen.get_height()}, whole map visible")
    for limit, label in ((60, "60 FPS limit"), (0, "no limit")):
        for target in TARGETS:
            times, burning, quality = measure(app, target, limit)
            if len(times) == 0:
                print(f"{label:13s} {target:4d} cells: not reached")
                continue
            print(f"{label:13s} {min(burning):3d}-{max(burning):3d} burning: {1000 / times.mean():5.1f} FPS, "
                  f"mean {times.mean():4.1f} ms, median {np.median(times):4.1f} ms, slowest 5 % from "
                  f"{np.percentile(times, 95):4.1f} ms, detail {min(quality):.0%}-{max(quality):.0%}, {len(times)} frames",
                  flush=True)


if __name__ == "__main__":
    main()
