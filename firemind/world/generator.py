"""Procedural map generation. The same seed and settings always produce the same world.

Order of construction (each step respects the previous ones):
    1. rivers, roads and bridges  2. villages  3. rocks, forest, bushes  4. individual props
"""

import numpy as np

from firemind.utils.noise import fractal_noise, smoothstep
from firemind.world.environment import PRESETS, Growth
from firemind.world.map_config import MapConfig, MapGenerationError, MapSize, validate_seed
from firemind.world.network import create_network, find_bridges
from firemind.world.terrain import FOREST_TYPES, Terrain
from firemind.world.world_map import House, Prop, Species, WorldMap, union_distance

VILLAGE_RADIUS = 9
MIN_HOUSES = 3            # fewer houses do not count as a village
VILLAGE_ATTEMPTS = 12     # places tried for each village before giving up
VARIANTS = 4              # graphical variations per prop type

NAME_FIRST = ("Willow", "Cedar", "Amber", "Falcon", "Silver", "Elk", "Juniper", "Raven",
              "Maple", "Stone", "Heron", "Alder")
NAME_SECOND = ("Creek", "Hollow", "Ridge", "Valley", "Bend", "Crossing", "Meadows", "Woods")


def generate_world(seed: int, config: MapConfig = MapConfig()) -> WorldMap:
    """Raises InvalidConfiguration for bad settings and MapGenerationError when
    the villages do not fit between the rivers and roads of this seed."""
    config.validate()
    validate_seed(seed)
    cols, rows = config.size.cols, config.size.rows
    growth = PRESETS[config.environment].growth
    rng = np.random.default_rng(seed)
    automatic_name = f"{rng.choice(NAME_FIRST)} {rng.choice(NAME_SECOND)}"

    # Coordinates of every cell centre.
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float32) + 0.5

    network = create_network(cols, rows, config.rivers, config.roads, rng, growth.river_width)
    river_edge = union_distance(network.rivers, x, y)  # > 0 inside the water
    road_edge = union_distance(network.roads, x, y)    # > 0 on a road

    terrain = np.full((rows, cols), Terrain.GRASS, dtype=np.uint8)
    terrain[river_edge > 0] = Terrain.WATER
    on_road = road_edge > 0
    terrain[on_road] = np.where(river_edge[on_road] > 0, Terrain.BRIDGE, Terrain.ROAD)

    villages, houses = _create_villages(config, network, river_edge, road_edge, rng)
    for house in houses:
        terrain[house.row:house.row + house.rows, house.col:house.col + house.cols] = Terrain.BUILDING

    potential = _create_potential(x, y, river_edge, villages, growth, rng)
    square = np.zeros(terrain.shape, dtype=bool)  # village squares of maps without roads stay clear
    if not network.roads:
        for vx, vy in villages:
            square |= np.hypot(x - vx, y - vy) < 1.8
    plantable = _plant(terrain, config, potential, river_edge, road_edge, square, houses, rng)

    trees, bushes, rocks, conifer_chance = create_props(terrain, growth, rng)
    tree_count = np.zeros((rows, cols), dtype=np.int32)
    for tree in trees:
        tree_count[int(tree.y), int(tree.x)] += 1

    return WorldMap(
        seed=seed, config=config, name=config.name.strip() or automatic_name,
        terrain=terrain, vegetation=np.clip(potential, 0, 1).astype(np.float32),
        trees=trees, bushes=bushes, rocks=rocks, houses=houses, villages=villages,
        rivers=network.rivers, roads=network.roads, bridges=find_bridges(network),
        plantable=plantable, tree_count=tree_count, conifer_chance=conifer_chance)


# --- Villages ----------------------------------------------------------------

def _create_villages(config: MapConfig, network, river_edge, road_edge, rng: np.random.Generator):
    """Place every village next to a road, or on open land when the map has no roads."""
    rows, cols = river_edge.shape
    if network.roads:
        spots = np.concatenate([road.points for road in network.roads])
        spots = spots[(spots[:, 0] > 2) & (spots[:, 0] < cols - 2) & (spots[:, 1] > 2) & (spots[:, 1] < rows - 2)]
    else:
        y, x = np.mgrid[3:rows - 3, 3:cols - 3]
        spots = np.column_stack((x.ravel(), y.ravel())) + 0.5
    x, y = spots[:, 0], spots[:, 1]
    dryness = -union_distance(network.rivers, x, y)
    border = np.minimum.reduce((x, cols - x, y + 1, rows - y + 1))

    blocked = (river_edge > -1.3) | (road_edge > -0.6)
    centres: list[tuple[float, float]] = []
    houses: list[House] = []
    for number in range(config.villages):
        spacing = np.min([np.hypot(x - cx, y - cy) for cx, cy in centres], axis=0) if centres else np.full(len(x), 99.0)
        usable = np.ones(len(x), dtype=bool)
        for _ in range(VILLAGE_ATTEMPTS):
            if not usable.any():
                break
            good = np.flatnonzero(usable & (dryness > 6) & (border > 8) & (spacing > 18))
            if len(good):
                spot = int(rng.choice(good))
            else:  # no ideal place: take the one whose weakest property is best
                quality = np.minimum.reduce((dryness / 6, border / 8, spacing / 18))
                spot = int(np.where(usable, quality, -np.inf).argmax())
            centre = float(x[spot]), float(y[spot])
            wanted = int(rng.integers(8, 12))
            if config.size is MapSize.SMALL:
                wanted = round(wanted * 0.6)
            elif config.villages > 1:
                wanted = round(wanted * 0.8)
            attempt = blocked.copy()
            placed = _place_houses(centre, wanted, attempt, road_edge, bool(network.roads), rng)
            if len(placed) >= MIN_HOUSES:
                centres.append(centre)
                houses += placed
                blocked = attempt
                break
            usable &= np.hypot(x - centre[0], y - centre[1]) > 3  # try somewhere else
        if len(centres) <= number:
            raise MapGenerationError(
                f"Only {len(centres)} of {config.villages} villages fit on this map. "
                "Try another seed, a larger map, or fewer villages, rivers or roads.")
    return tuple(centres), tuple(houses)


def _place_houses(centre, wanted: int, blocked, road_edge, has_road: bool, rng: np.random.Generator) -> list[House]:
    """Place houses close to the centre one by one (marks their cells in `blocked`)."""
    rows, cols = blocked.shape
    vx, vy = centre
    if not has_road:  # keep a small open square where the footpaths meet
        blocked[max(0, int(vy) - 1):int(vy) + 2, max(0, int(vx) - 1):int(vx) + 2] = True
    houses: list[House] = []
    for _ in range(wanted):
        width, height = ((3, 2), (2, 2), (3, 3), (2, 3))[rng.choice(4, p=(0.45, 0.2, 0.15, 0.2))]
        best, best_cost = None, np.inf
        for row in range(max(1, int(vy) - VILLAGE_RADIUS), min(rows - height, int(vy) + VILLAGE_RADIUS)):
            for col in range(max(1, int(vx) - VILLAGE_RADIUS), min(cols - width, int(vx) + VILLAGE_RADIUS)):
                if blocked[row:row + height, col:col + width].any():
                    continue
                # Prefer spots near the road and the village centre; the random
                # term keeps the houses from lining up like a grid.
                middle = (row + height // 2, col + width // 2)
                to_centre = np.hypot(col + width / 2 - vx, row + height / 2 - vy)
                cost = -road_edge[middle] + 0.45 * to_centre + rng.uniform(0, 2.2)
                if cost < best_cost:
                    best, best_cost = (col, row), cost
        if best is None:
            break
        col, row = best
        houses.append(House(col, row, width, height, int(rng.integers(0, 1000))))
        # Keep at least one free cell between neighbouring houses.
        blocked[max(0, row - 1):row + height + 1, max(0, col - 1):col + width + 1] = True
    return houses


# --- Vegetation --------------------------------------------------------------

def _create_potential(x, y, river_edge, villages, growth: Growth, rng: np.random.Generator) -> np.ndarray:
    """Growth potential: natural noise, wetter near rivers, cleared around villages."""
    field = fractal_noise(*x.shape, growth.cluster_size, 3, rng)
    field += growth.moisture * np.exp(-np.square(river_edge / 5))
    for vx, vy in villages:
        field -= 0.75 * smoothstep(10, 4, np.hypot(x - vx, y - vy))
    return field


def _highest(score: np.ndarray, allowed: np.ndarray, count: int) -> np.ndarray:
    """Mask of the `count` allowed cells with the highest score.

    Choosing by rank instead of by a fixed threshold is what makes a density
    setting exact while the shape of the score still decides where things grow.
    """
    mask = np.zeros(score.size, dtype=bool)
    order = np.argsort(np.where(allowed, -score, np.inf), axis=None, kind="stable")
    mask[order[:min(count, np.count_nonzero(allowed))]] = True
    return mask.reshape(score.shape)


def _plant(terrain, config: MapConfig, potential, river_edge, road_edge, square, houses,
           rng: np.random.Generator) -> np.ndarray:
    """Turn free grass into rocks, forest and bushes (modifies `terrain`); returns the plantable land."""
    shape = terrain.shape
    free = (terrain == Terrain.GRASS) & (road_edge < -0.5) & (river_edge < -0.35) & ~square
    # Trees need more room so that canopies never cover the road, houses or water.
    plantable = free & (road_edge < -1.2) & (river_edge < -0.7)
    for h in houses:
        plantable[max(0, h.row - 1):h.row + h.rows + 1, max(0, h.col - 1):h.col + h.cols + 1] = False
    land = np.count_nonzero(plantable)

    # Rocks: mostly outcrops at the peaks of a separate noise field, plus some single stones.
    rock_cells = round(land * config.rock_density / 100)
    outcrop = _highest(fractal_noise(*shape, 4, 3, rng), plantable, round(rock_cells * 0.82))
    rocks = outcrop | _highest(rng.random(shape), plantable & ~outcrop, rock_cells - np.count_nonzero(outcrop))
    terrain[rocks] = Terrain.ROCK

    # Forest grows where the potential is highest; its core becomes dense forest.
    forest_cells = min(round(land * config.forest_density / 100), land - np.count_nonzero(rocks))
    forest = _highest(potential, plantable & ~rocks, forest_cells)
    terrain[forest] = Terrain.SPARSE_FOREST
    terrain[_highest(potential, forest, round(forest_cells * config.dense_share / 100))] = Terrain.DENSE_FOREST

    # Bushes: weighted random choice in which cells at the forest edge count about 3 times more.
    padded = np.pad(forest, 1)
    near_forest = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    open_land = free & (terrain == Terrain.GRASS)
    score = rng.random(shape) ** np.where(near_forest, 1.0, 2.8)
    bush_cells = round(np.count_nonzero(open_land) * config.bush_density / 100)
    terrain[_highest(score, open_land, bush_cells)] = Terrain.BUSH
    return plantable


# --- Individual props ----------------------------------------------------------

QUADRANTS = np.array(((0.27, 0.27), (0.73, 0.73), (0.73, 0.27), (0.27, 0.73)))


def _scatter(col: int, row: int, count: int, jitter: float, rng: np.random.Generator):
    """Up to 4 well-spread random positions that always stay inside the cell."""
    spots = QUADRANTS[(np.arange(count) + rng.integers(4)) % 4] if count > 1 else np.array(((0.5, 0.5),))
    if count == 2:  # use opposite corners
        spots = QUADRANTS[:2] if rng.random() < 0.5 else QUADRANTS[2:]
    offsets = np.clip(spots + rng.uniform(-jitter, jitter, (count, 2)), 0.05, 0.95)
    return [(col + float(dx), row + float(dy)) for dx, dy in offsets]


def create_props(terrain, growth: Growth, rng: np.random.Generator):
    """Trees, bushes and rocks of a whole map, and the chance of conifers in every cell."""
    trees, bushes, rocks = [], [], []
    # Regions of low values grow broadleaf trees, regions of high values conifers.
    conifer_chance = smoothstep(0.35, 0.7, fractal_noise(*terrain.shape, 11, 2, rng) + growth.conifers)
    for (row, col), value in np.ndenumerate(terrain):
        props = create_cell_props(value, col, row, conifer_chance[row, col], growth, rng)
        (trees if value in FOREST_TYPES else bushes if value == Terrain.BUSH else rocks).extend(props)
    return tuple(trees), tuple(bushes), tuple(rocks), conifer_chance


def create_cell_props(terrain: int, col: int, row: int, conifer_chance: float, growth: Growth,
                      rng: np.random.Generator) -> list[Prop]:
    """What grows or lies in one cell. The map editor uses the same rules (see planting.py)."""
    props = []
    if terrain in FOREST_TYPES:
        dense = terrain == Terrain.DENSE_FOREST
        count = int(rng.integers(3, 5) if dense else rng.integers(1, 3))
        for x, y in _scatter(col, row, count, 0.2, rng):
            if rng.random() < conifer_chance:
                kind = Species.SPRUCE if rng.random() < growth.spruce_share else Species.PINE
            else:
                kind = rng.choice((Species.OAK, Species.MAPLE, Species.BIRCH), p=growth.broadleaf)
            size = rng.choice(3, p=(0.25, 0.45, 0.3) if dense else (0.35, 0.45, 0.2))
            props.append(Prop(x, y, int(size), int(rng.integers(VARIANTS)), int(kind)))
    elif terrain == Terrain.BUSH:
        for x, y in _scatter(col, row, int(rng.integers(2, 5)), 0.18, rng):
            props.append(Prop(x, y, int(rng.integers(3)), int(rng.integers(VARIANTS))))
    elif terrain == Terrain.ROCK:
        for x, y in _scatter(col, row, int(rng.integers(1, 4)), 0.3, rng):
            props.append(Prop(x, y, int(rng.integers(3)), int(rng.integers(VARIANTS))))
    return props
