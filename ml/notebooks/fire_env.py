"""The game as an environment for reinforcement learning. Put this file in ml/notebooks/. Never imports pygame.

    env = FireEnv()
    state = env.reset(seed=1)        # what the agent sees: (dig time, distance to the village)
    reward, info = env.step(1)       # the agent digs; the fire runs to its end; the agent gets its points

One game = one decision: how far from the fire should the trench be?
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the project folder

from firemind.simulation.fire_state import FireState
from firemind.simulation.headless import HeadlessSimulation
from firemind.simulation.weather import Weather, WindDirection
from firemind.world.terrain import FOREST_TYPES

ACTIONS = ["Near", "Medium", "Far"]
TRENCH_DISTANCE = [3, 5, 7]             # cells between the first fire and the trench
DIG_TIMES = ["1 min per cell", "2 min per cell"]
VILLAGE = ["Village close", "Village middle", "Village far"]
CELLS = 20                              # most cells that may be dug
UNLIMITED = 10 ** 6


class FireEnv:
    def reset(self, seed: int) -> tuple[int, int]:
        """Prepare a new game. Maps whose village is already safe are skipped."""
        chance = np.random.default_rng(seed)
        while not self._new_game(chance):
            pass
        self.state = int(chance.integers(2)), int(np.digitize(self.distance, [13, 21]))
        return self.state

    def step(self, action: int) -> tuple[float, dict]:
        """Dig at the chosen distance while the fire advances, then let it burn to the end."""
        cells = plan_trench(self.game, self.fire, TRENCH_DISTANCE[action]) or []
        cells.sort(key=lambda cell: math.dist(cell, self.fire))
        self.game.ignite(*self.fire)
        dug = 0
        for cell in cells[:CELLS]:
            dug += self.game.build_firebreaks([cell])
            self.game.advance(self.state[0] + 1)
        result = self.game.run()
        saved = result.buildings - result.buildings_affected
        trees = 100 * result.trees_remaining / result.trees_at_start
        reward = 10 * saved + 0.1 * trees - 0.1 * dug
        return reward, {"houses_saved": saved, "houses": result.buildings, "trees": round(trees), "cells": dug,
                        "village_safe": saved == result.buildings}

    def _new_game(self, chance: np.random.Generator) -> bool:
        winds = [wind for wind in WindDirection if wind is not WindDirection.CALM]
        weather = Weather(winds[chance.integers(len(winds))], int(chance.integers(5, 51)),
                          int(chance.integers(21, 44)), int(chance.integers(11, 97)))
        self.game = HeadlessSimulation.create(int(chance.integers(10 ** 9)), weather=weather)
        houses = np.array([(house.row, house.col) for house in self.game.world.houses])
        forest = np.argwhere(np.isin(np.asarray(self.game.world.terrain), FOREST_TYPES)
                             & (self.game.fire.state == FireState.UNBURNED))
        if not len(houses) or not len(forest):
            return False
        distance = np.hypot(*(forest[:, None] - houses).transpose(2, 0, 1)).min(axis=1)
        possible = (distance >= 8) & (distance <= 30)
        if not possible.any():
            return False
        chosen = chance.choice(np.flatnonzero(possible))
        self.fire = int(forest[chosen][1]), int(forest[chosen][0])  # column, row
        self.distance = float(distance[chosen])
        trench = plan_trench(self.game, self.fire, TRENCH_DISTANCE[0])
        return trench is None or len(trench) > 0  # no cell needed: rivers and roads already protect the village


def plan_trench(game: HeadlessSimulation, fire: tuple[int, int], distance: int) -> list[tuple[int, int]] | None:
    """The fewest cells that separate the fire from the village, none closer to the fire than `distance`.

    TEMPORARY: a ready-made method (minimum cut). The A* search of the project will replace this function.
    None if no trench is possible at this distance.
    """
    burnable = game.fire.state == FireState.UNBURNED
    rows, cols = burnable.shape
    number = np.arange(rows * cols).reshape(rows, cols)
    row, col = np.mgrid[:rows, :cols]
    too_close = np.maximum(abs(row - fire[1]), abs(col - fire[0])) <= distance
    goal = 2 * rows * cols
    start, end = [2 * number[burnable]], [2 * number[burnable] + 1]
    capacity = [np.where(too_close[burnable], UNLIMITED, 1)]

    def connect(a, b):
        start.append(a), end.append(b), capacity.append(np.full(len(a), UNLIMITED))

    for down in (-1, 0, 1):
        for right in (-1, 0, 1):
            if down or right:
                here = slice(max(0, -down), rows - max(0, down)), slice(max(0, -right), cols - max(0, right))
                there = slice(max(0, down), rows + min(0, down)), slice(max(0, right), cols + min(0, right))
                both = burnable[here] & burnable[there]
                connect(2 * number[here][both] + 1, 2 * number[there][both])

    village = np.zeros_like(burnable)
    for house in game.world.houses:
        village[max(0, house.row - 1):house.row + house.rows + 1, max(0, house.col - 1):house.col + house.cols + 1] = True
    beside = number[village & burnable]
    connect(2 * beside + 1, np.full(len(beside), goal))

    graph = csr_matrix((np.concatenate(capacity).astype(np.int32), (np.concatenate(start), np.concatenate(end))),
                       shape=(goal + 1, goal + 1))
    source = 2 * number[fire[1], fire[0]]
    flow = maximum_flow(graph, int(source), goal)
    if flow.flow_value >= UNLIMITED:
        return None
    left = (graph - flow.flow).tocsr()
    left.data[left.data < 0] = 0
    left.eliminate_zeros()
    reached = np.zeros(goal + 1, bool)
    reached[breadth_first_order(left, int(source), return_predecessors=False)] = True
    cut = burnable & reached[2 * number] & ~reached[2 * number + 1]
    return [(int(c), int(r)) for r, c in np.argwhere(cut)]
