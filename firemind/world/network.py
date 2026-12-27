"""Rivers and roads.

All rivers run in one direction and stay in separate lanes, so they never touch.
"Crossing" roads run in the other direction and use one bridge per river.
"Parallel" roads run along the rivers in a lane of their own and only meet the
crossing roads, which creates junctions.
"""

from dataclasses import dataclass

import numpy as np

from firemind.utils.noise import smoothstep
from firemind.world.world_map import Bridge, Path, union_distance

PATH_STEP = 0.2           # distance between two path points, in cells
ROAD_HALF_WIDTH = 0.7
MIN_ROAD_LANE = 9.0       # a parallel road needs a lane at least this wide (cells)
MAX_ATTEMPTS = 8


@dataclass(frozen=True)
class Network:
    rivers: tuple[Path, ...]
    crossing_roads: tuple[Path, ...]
    parallel_roads: tuple[Path, ...]

    @property
    def roads(self) -> tuple[Path, ...]:
        return self.crossing_roads + self.parallel_roads


def create_network(cols: int, rows: int, rivers: int, roads: int, rng: np.random.Generator,
                   river_width: float = 1.0) -> Network:
    """Draw curves until they form a coherent network.

    Every attempt bends the curves less. The last one uses straight parallel
    lines, which cannot collide, so the loop always ends with a valid result.
    """
    vertical = rng.random() < 0.6  # direction of the rivers
    for attempt in range(MAX_ATTEMPTS):
        bend = 1 - attempt / (MAX_ATTEMPTS - 1)
        network = _draw_network(cols, rows, vertical, rivers, roads, bend, rng, river_width)
        if is_coherent(network, cols, rows):
            break
    return network


def _draw_network(cols, rows, vertical, river_count, road_count, bend, rng, river_width=1.0) -> Network:
    along, across = (rows, cols) if vertical else (cols, rows)  # map size along / across the rivers

    # Every second road runs parallel to the rivers, provided there is room for its lane.
    parallel_count = road_count // 2
    while parallel_count and across / (river_count + parallel_count) < MIN_ROAD_LANE:
        parallel_count -= 1
    crossing_count = road_count - parallel_count

    lanes = ["river"] * river_count + ["road"] * parallel_count
    if river_count and parallel_count:
        rng.shuffle(lanes)
    lane_width = across / max(1, len(lanes))
    jitter, swing = (0.14, 0.17) if len(lanes) == 1 else (0.08, 0.21)

    t = np.arange(-3, along + 3, PATH_STEP)
    river_lines, parallel_lines, rivers = [], [], []
    for i, kind in enumerate(lanes):
        centre = lane_width * (i + rng.uniform(0.5 - jitter * bend, 0.5 + jitter * bend))
        slope = 1.0 if kind == "river" else 0.6
        line = _meander(t, along, centre, lane_width * swing * bend, slope, rng)
        if kind == "road":
            parallel_lines.append(line)
            continue
        waves = np.sin(t * 0.31 + rng.uniform(0, 6)) + 0.6 * np.sin(t * 0.73 + rng.uniform(0, 6))
        narrow = min(1.0, lane_width / 14)  # several rivers on a small map are thinner
        half_width = (rng.uniform(1.45, 1.75) + 0.28 * waves) * narrow * river_width
        river_lines.append(line)
        rivers.append(Path(_points(t, line, vertical), half_width.astype(np.float32)))

    s = np.arange(-3, across + 3, PATH_STEP)
    road_lane = along / max(1, crossing_count)
    jitter = 0.10 if crossing_count == 1 else 0.06
    crossing_roads = []
    for i in range(crossing_count):
        centre = road_lane * (i + rng.uniform(0.5 - jitter * bend, 0.5 + jitter * bend))
        line = _meander(s, across, centre, road_lane * 0.18 * bend, 0.6, rng)
        line = _straighten_at_bridges(s, line, t, river_lines)
        crossing_roads.append(_road(_points(s, line, not vertical)))
    return Network(tuple(rivers), tuple(crossing_roads),
                   tuple(_road(_points(t, line, vertical)) for line in parallel_lines))


def _points(along: np.ndarray, offset: np.ndarray, vertical: bool) -> np.ndarray:
    return np.column_stack((offset, along) if vertical else (along, offset))


def _road(points: np.ndarray) -> Path:
    return Path(points, np.full(len(points), ROAD_HALF_WIDTH, dtype=np.float32))


def _meander(t: np.ndarray, length: float, centre: float, amplitude: float,
             max_slope: float, rng: np.random.Generator) -> np.ndarray:
    """A winding line: three sine waves of decreasing wavelength added together."""
    offset = np.zeros_like(t)
    for wavelength, weight in ((rng.uniform(0.8, 1.2), 1.0), (rng.uniform(0.38, 0.55), 0.55),
                               (rng.uniform(0.2, 0.27), 0.18)):
        offset += weight * np.sin(2 * np.pi * (t / (wavelength * length) + rng.random()))
    offset *= amplitude / np.abs(offset).max()
    steepest = np.abs(np.gradient(offset, t)).max()
    return centre + offset * (min(1.0, max_slope / steepest) if steepest > 0 else 1.0)


def _straighten_at_bridges(s: np.ndarray, road: np.ndarray, t: np.ndarray, river_lines) -> np.ndarray:
    """Make the road straight around every crossing so that bridges can be straight decks."""
    crossings = sorted(int(np.hypot(s[:, None] - river[None, :], road[:, None] - t[None, :]).min(axis=1).argmin())
                       for river in river_lines)
    result = road.copy()
    slopes = np.gradient(road, s)
    for i, crossing in enumerate(crossings):
        gaps = [abs(s[crossing] - s[other]) for j, other in enumerate(crossings) if j != i]
        reach = min([8.0] + [0.48 * gap for gap in gaps])  # neighbouring bridges must not interfere
        line = road[crossing] + slopes[crossing] * (s - s[crossing])
        result += (line - road) * smoothstep(reach, reach * 0.4375, np.abs(s - s[crossing]))
    return result


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of every group of consecutive True values."""
    steps = np.diff(np.concatenate(([0], flags.astype(int), [0])))
    return list(zip(np.flatnonzero(steps == 1), np.flatnonzero(steps == -1) - 1))


def _water_runs(road: Path, river: Path) -> list[tuple[int, int]]:
    return _runs(river.signed_distance(*road.points.T) > 0)


def _gap(a: Path, b: Path) -> float:
    """Smallest free space between two paths."""
    return -max(b.signed_distance(*a.points.T) + a.half_width)


def is_coherent(network: Network, cols: int, rows: int) -> bool:
    """Check the rules described at the top of this file."""
    def inside(point) -> bool:
        return 0 <= point[0] < cols and 0 <= point[1] < rows

    for group, space in ((network.rivers, 2.0), (network.crossing_roads, 2.0), (network.parallel_roads, 2.0)):
        for i, path in enumerate(group):
            if any(_gap(path, other) < space for other in group[i + 1:]):
                return False
    for river in network.rivers:
        if any(_gap(road, river) < 0.8 for road in network.parallel_roads):
            return False
        for road in network.crossing_roads:
            runs = _water_runs(road, river)
            if len(runs) != 1 or not all(inside(road.points[i]) for i in runs[0]):
                return False
    for parallel in network.parallel_roads:
        for road in network.crossing_roads:
            runs = _runs(parallel.signed_distance(*road.points.T) > 0)
            if len(runs) != 1:
                return False
            junction = road.points[sum(runs[0]) // 2]
            # A junction must not lie on a bridge.
            if union_distance(network.rivers, *junction) > -2.2:
                return False
    return True


def find_bridges(network: Network) -> tuple[Bridge, ...]:
    """One bridge wherever a road enters and leaves the water, plus an abutment on both banks."""
    margin = round(0.9 / PATH_STEP)
    bridges = []
    for road in network.crossing_roads:
        for river in network.rivers:
            for first, last in _water_runs(road, river):
                start = road.points[max(first - margin, 0)]
                end = road.points[min(last + margin, len(road.points) - 1)]
                bridges.append(((float(start[0]), float(start[1])), (float(end[0]), float(end[1]))))
    return tuple(bridges)
