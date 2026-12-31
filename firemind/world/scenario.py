"""Save maps to files and load them again. Contains no drawing code and does not import pygame.

A scenario is stored as readable JSON text (version 1):

    seed, config        recreate the generated map
    terrain             the complete grid, one letter per cell
    cells               what differs from the generated map: plants, rocks and growth of single cells
    houses, firebreaks  all houses; what stood where firebreaks are now
    weather             wind, temperature and humidity

Loading generates the map again, applies the differences and compares the result with the stored grid. A damaged or
manipulated file is therefore noticed. JSON only contains data, so a file can never execute anything.
"""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from firemind.simulation.weather import Weather, WindDirection
from firemind.world.environment import Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import LIMITS, MAX_NAME_LENGTH, MapConfig, MapSize, Origin
from firemind.world.terrain import FOREST_TYPES, VEGETATION, Terrain
from firemind.world.world_map import Cell, Content, House, Prop, Species, WorldMap, props_by_cell, with_contents

FORMAT, VERSION = "firemind-scenario", 1
SUFFIX = ".json"
LARGEST_FILE = 8_000_000  # bytes; the largest possible map needs much less
MOST_PROPS = 8            # per cell
VARIANTS = 4
LETTERS = {Terrain.GRASS: "g", Terrain.BUSH: "b", Terrain.SPARSE_FOREST: "s", Terrain.DENSE_FOREST: "d", Terrain.WATER: "w",
           Terrain.ROCK: "r", Terrain.ROAD: "=", Terrain.BRIDGE: "#", Terrain.BUILDING: "H", Terrain.FIREBREAK: "f"}
FIXED = (Terrain.ROAD, Terrain.BRIDGE)  # cannot be edited, so they must be where the generator puts them


class ScenarioError(ValueError):
    """The file cannot be used. The message is meant for the user."""


@dataclass(frozen=True)
class Scenario:
    world: WorldMap
    generated: WorldMap  # the same map without any edits
    weather: Weather


@dataclass(frozen=True)
class SavedScenario:
    """Entry of the list in the Load dialog."""
    path: Path
    name: str
    details: str


# --- Writing ---------------------------------------------------------------------------------

def differences(world: WorldMap, generated: WorldMap) -> dict[Cell, Content]:
    """Content of all cells that differ from the generated map."""
    props, original = props_by_cell(world), props_by_cell(generated)
    changed = {(col, row) for row, col in np.argwhere(
        (world.terrain != generated.terrain) | (world.vegetation != generated.vegetation)
        | (world.plantable != generated.plantable)).tolist()}
    changed |= {cell for cell in props.keys() | original.keys() if props.get(cell, ()) != original.get(cell, ())}
    return {cell: (world.terrain_at(*cell), props.get(cell, ())) for cell in sorted(changed)}


def scenario_to_dict(world: WorldMap, weather: Weather, name: str) -> dict:
    config, generated = world.config, generate_world(world.seed, world.config)
    return {
        "format": FORMAT, "version": VERSION, "name": name, "seed": world.seed,
        "config": {"name": config.name, "size": config.size.name, "environment": config.environment.name,
                   "origin": config.origin.name, **config.values},
        "cols": world.cols, "rows": world.rows,
        "weather": {"wind": weather.wind.name, "wind_speed": weather.wind_speed, "temperature": weather.temperature,
                    "humidity": weather.humidity},
        "houses": [[house.col, house.row, house.cols, house.rows, house.style] for house in world.houses],
        "terrain": ["".join(LETTERS[Terrain(value)] for value in row) for row in world.terrain.tolist()],
        "cells": [{"at": list(cell), "growth": float(world.vegetation[cell[1], cell[0]]),
                   "plantable": bool(world.plantable[cell[1], cell[0]]), "props": _props_to_list(props)}
                  for cell, (_, props) in differences(world, generated).items()],
        "firebreaks": [{"at": list(cell), "terrain": terrain.name, "props": _props_to_list(props)}
                       for cell, (terrain, props) in sorted(world.cleared.items())],
    }


def _props_to_list(props: tuple[Prop, ...]) -> list:
    return [[prop.x, prop.y, prop.size, prop.variant, prop.kind] for prop in props]


def save_scenario(path: Path, world: WorldMap, weather: Weather, name: str) -> None:
    """Raises ScenarioError if the file cannot be written. An existing file is only replaced by a complete new one."""
    text = json.dumps(scenario_to_dict(world, weather, name), separators=(",", ":"))
    temporary = path.with_suffix(".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise ScenarioError(f"The file could not be written: {error.strerror or error}") from error


def file_name(name: str) -> str:
    """A file name for a scenario name. Characters that Windows does not allow become "_"."""
    safe = re.sub(r"[^\w\- ]", "_", name).strip()
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", safe):  # reserved by Windows
        safe += "_"
    return (safe or "scenario") + SUFFIX


# --- Reading ----------------------------------------------------------------------------------

def load_scenario(path: Path) -> Scenario:
    """Raises ScenarioError with an explanation if the file is missing, damaged or from another version."""
    return scenario_from_dict(_read(path))


def _read(path: Path) -> dict:
    def refuse(value: str):
        raise ScenarioError(f"The file contains the invalid number {value}")

    try:
        if path.stat().st_size > LARGEST_FILE:
            raise ScenarioError("The file is too large for a scenario")
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)
    except OSError as error:
        raise ScenarioError(f"The file could not be read: {error.strerror or error}") from error
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ScenarioError("The file is damaged or not a scenario") from error
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ScenarioError("This is not a FireMind scenario")
    if data.get("version") != VERSION:
        raise ScenarioError(f"Scenario version {data.get('version')} is not supported, only version {VERSION}")
    return data


def scenario_from_dict(data: dict) -> Scenario:
    try:
        return _build(data)
    except ScenarioError:
        raise
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OverflowError, RuntimeError) as error:
        raise ScenarioError(f"The file is damaged ({type(error).__name__}: {str(error)[:60]})") from error


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ScenarioError(f"The file is damaged: {message}")


def _whole(value, low: int, high: int) -> int:
    _require(type(value) is int and low <= value <= high, "a number is out of range")
    return value


def _number(value, low: float, high: float) -> float:
    _require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high, "a number is out of range")
    return value


def _build(data: dict) -> Scenario:
    settings = data["config"]
    config = MapConfig(name=settings["name"], size=MapSize[settings["size"]], environment=Environment[settings["environment"]],
                       origin=Origin[settings["origin"]], **{field: settings[field] for field in LIMITS})
    name = data["name"]
    _require(isinstance(name, str) and 0 < len(name) <= MAX_NAME_LENGTH and name.isprintable(), "the name is not valid")
    conditions = data["weather"]
    weather = Weather(WindDirection[conditions["wind"]], conditions["wind_speed"], conditions["temperature"],
                      conditions["humidity"])
    generated = generate_world(data["seed"], config)  # checks the seed and the settings

    letters = {letter: terrain for terrain, letter in LETTERS.items()}
    rows = data["terrain"]
    _require((data["cols"], data["rows"]) == (generated.cols, generated.rows) and len(rows) == generated.rows
             and all(len(row) == generated.cols for row in rows), "the size of the map does not fit")
    terrain = np.array([[letters[letter] for letter in row] for row in rows], dtype=np.uint8)
    fixed = np.isin(terrain, FIXED) | np.isin(generated.terrain, FIXED)
    _require(np.array_equal(terrain[fixed], generated.terrain[fixed]), "roads or bridges are not where they belong")

    contents: dict[Cell, Content] = {}
    vegetation, plantable = generated.vegetation.copy(), generated.plantable.copy()
    for entry in data["cells"]:
        cell = col, row = _cell(entry["at"], generated)
        kind = Terrain(int(terrain[row, col]))
        contents[cell] = kind, _read_props(entry["props"], cell, kind)
        vegetation[row, col] = _number(entry["growth"], 0, 1)
        _require(isinstance(entry["plantable"], bool), "a value has the wrong type")
        plantable[row, col] = entry["plantable"]
    houses = _read_houses(data["houses"], terrain)
    cleared = {}
    for entry in data["firebreaks"]:
        cell, kind = _cell(entry["at"], generated), Terrain[entry["terrain"]]
        _require(kind in VEGETATION, "a firebreak has replaced something that is not vegetation")
        cleared[cell] = kind, _read_props(entry["props"], cell, kind)
    _require(cleared.keys() == {(col, row) for row, col in np.argwhere(terrain == Terrain.FIREBREAK).tolist()},
             "the firebreaks do not fit the terrain")

    world = with_contents(generated, contents, vegetation=vegetation, plantable=plantable, houses=houses, cleared=cleared,
                          name=name)
    _require(np.array_equal(world.terrain, terrain), "the terrain does not fit the seed of the map")
    return Scenario(world, generated, weather)


def _cell(value, world: WorldMap) -> Cell:
    col, row = value
    return _whole(col, 0, world.cols - 1), _whole(row, 0, world.rows - 1)


def _read_props(entries: list, cell: Cell, terrain: Terrain) -> tuple[Prop, ...]:
    _require(isinstance(entries, list) and len(entries) <= MOST_PROPS, "too many plants in one cell")
    may_grow = terrain in FOREST_TYPES or terrain in (Terrain.BUSH, Terrain.ROCK)
    _require(may_grow or not entries, "plants stand where none can grow")
    props = []
    for x, y, size, variant, kind in entries:
        x, y = float(_number(x, cell[0], cell[0] + 1)), float(_number(y, cell[1], cell[1] + 1))
        _require((int(x), int(y)) == cell, "a plant stands outside its cell")
        props.append(Prop(x, y, _whole(size, 0, 2), _whole(variant, 0, VARIANTS - 1),
                          _whole(kind, 0, len(Species) - 1 if terrain in FOREST_TYPES else 0)))
    return tuple(props)


def _read_houses(entries: list, terrain: np.ndarray) -> tuple[House, ...]:
    houses, covered = [], np.zeros(terrain.shape, dtype=np.int32)
    for col, row, cols, rows, style in entries:
        house = House(_whole(col, 0, terrain.shape[1]), _whole(row, 0, terrain.shape[0]), _whole(cols, 2, 3),
                      _whole(rows, 2, 3), _whole(style, 0, 999))
        _require(house.col + house.cols <= terrain.shape[1] and house.row + house.rows <= terrain.shape[0],
                 "a house reaches over the border of the map")
        covered[house.row:house.row + house.rows, house.col:house.col + house.cols] += 1
        houses.append(house)
    _require(np.array_equal(covered, terrain == Terrain.BUILDING), "the houses overlap or do not fit the terrain")
    return tuple(houses)


def list_scenarios(folder: Path) -> list[SavedScenario]:
    """All readable scenarios of a folder, the newest first. Other files are ignored."""
    found = []
    for path in folder.glob(f"*{SUFFIX}") if folder.is_dir() else ():
        try:
            data = _read(path)
            size = MapSize[data["config"]["size"]].label
            found.append((path.stat().st_mtime, SavedScenario(path, str(data["name"])[:MAX_NAME_LENGTH],
                                                             f"{size} map, seed {int(data['seed'])}")))
        except (ScenarioError, OSError, KeyError, TypeError, ValueError):
            continue
    return [entry for _, entry in sorted(found, key=lambda pair: pair[0], reverse=True)]
