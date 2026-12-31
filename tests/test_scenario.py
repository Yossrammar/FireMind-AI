"""Saving and loading scenarios. Nothing in this file uses pygame."""

import copy
import json

import numpy as np
import pytest

from firemind.editor import EDITOR_TOOLS, HOUSE_TOOL, MapEditor
from firemind.simulation.engine import FireSimulation
from firemind.simulation.firebreaks import build_firebreaks, remove_firebreaks
from firemind.simulation.weather import NORMAL, WEATHER_PRESETS, Weather, WindDirection
from firemind.world.environment import Environment
from firemind.world.generator import generate_world
from firemind.world.map_config import MapConfig, MapSize, preset_config
from firemind.world.scenario import (ScenarioError, differences, file_name, list_scenarios, load_scenario, save_scenario,
                                     scenario_from_dict, scenario_to_dict)
from firemind.world.terrain import VEGETATION, Terrain
from firemind.world.world_map import props_by_cell

GRIDS = "terrain", "vegetation", "plantable", "tree_count"


def assert_same(a, b):
    for name in GRIDS:
        first, second = getattr(a, name), getattr(b, name)
        assert first.dtype == second.dtype and np.array_equal(first, second), name
    assert props_by_cell(a) == props_by_cell(b) and a.houses == b.houses and a.cleared == b.cleared
    assert (a.seed, a.config, a.cols, a.rows, a.villages) == (b.seed, b.config, b.cols, b.rows, b.villages)


def edited(world):
    """All kinds of edits on one map, and firebreaks."""
    editor, rng = MapEditor(world), np.random.default_rng(world.seed)
    for i in range(40):
        editor.tool = EDITOR_TOOLS[i % 6]
        editor.brush_size = int(rng.choice((1, 3, 5)))
        editor.paint(editor.cells_under_brush(int(rng.integers(world.cols)), int(rng.integers(world.rows))))
    editor.tool = HOUSE_TOOL
    if editor.houses:
        editor.click_house((editor.houses[0].col, editor.houses[0].row))
    built = 0
    for cell in rng.integers(2, 28, (400, 2)).tolist():
        if built < 3 and editor.house_at(tuple(cell)) is None:
            built += editor.click_house(tuple(cell))[1] == "House built"
    assert built == 3
    world = editor.edited_map()
    cells = [(int(c), int(r)) for r, c in np.argwhere(np.isin(world.terrain, VEGETATION))[::37]]
    return build_firebreaks(world, FireSimulation.for_world(world), cells)[0]


@pytest.fixture(scope="module")
def small():
    return edited(generate_world(8, MapConfig(size=MapSize.SMALL)))


@pytest.fixture(scope="module")
def document(small):
    return scenario_to_dict(small, WEATHER_PRESETS["Windy"], "My map")


@pytest.mark.parametrize("environment", Environment)
@pytest.mark.parametrize("size", MapSize)
def test_everything_is_preserved(environment, size, tmp_path):
    world, weather = edited(generate_world(17, preset_config(environment, size))), Weather(WindDirection.NE, 33, 28, 19)
    path = tmp_path / "folder" / "a.json"
    save_scenario(path, world, weather, "Name äöü")
    loaded = load_scenario(path)
    assert_same(loaded.world, world)
    assert loaded.weather == weather and loaded.world.name == "Name äöü"
    assert_same(loaded.generated, generate_world(world.seed, world.config))
    assert not path.with_suffix(".tmp").exists()

    fires = [FireSimulation.for_world(w, weather=weather) for w in (world, loaded.world)]
    row, col = np.argwhere(np.isin(world.terrain, VEGETATION))[400].tolist()
    for fire in fires:
        assert fire.ignite(col, row)
        for _ in range(50):
            fire.step()
    assert np.array_equal(fires[0].state, fires[1].state) and np.array_equal(fires[0].fuel, fires[1].fuel)


def test_saving_a_loaded_scenario_gives_the_same_file(small, tmp_path):
    first, second = tmp_path / "1.json", tmp_path / "2.json"
    save_scenario(first, small, NORMAL, "A")
    save_scenario(second, load_scenario(first).world, NORMAL, "A")
    assert first.read_bytes() == second.read_bytes()


def test_an_unedited_map_has_no_differences(one_world, tmp_path):
    save_scenario(tmp_path / "a.json", one_world, NORMAL, "A")
    loaded = load_scenario(tmp_path / "a.json")
    assert not differences(loaded.world, loaded.generated)
    assert_same(loaded.world, one_world)


def test_firebreaks_of_a_loaded_scenario_can_be_removed(small, document):
    world = scenario_from_dict(copy.deepcopy(document)).world
    restored, changed = remove_firebreaks(world, FireSimulation.for_world(world), list(world.cleared))
    assert len(changed) == len(small.cleared) > 10 and not np.any(restored.terrain == Terrain.FIREBREAK)


# --- Invalid files --------------------------------------------------------------------------------------

@pytest.mark.parametrize("content", [b"", b"hello", b"[1, 2]", b"{}", b"\xff\xfe\x00", b'{"format": "firemind-scenario", "version": 99}',
                                     b'{"format": "firemind-scenario", "version": 1}', b"[" * 100_000,
                                     b'{"format": "firemind-scenario", "version": 1, "seed": NaN}'])
def test_other_files_are_refused(content, tmp_path):
    path = tmp_path / "bad.json"
    path.write_bytes(content)
    with pytest.raises(ScenarioError) as error:
        load_scenario(path)
    assert str(error.value)


def test_missing_files_and_folders(tmp_path):
    with pytest.raises(ScenarioError):
        load_scenario(tmp_path / "nothing.json")
    assert list_scenarios(tmp_path / "nothing") == []


def _set(*keys, value):
    def change(data):
        for key in keys[:-1]:
            data = data[key]
        data[keys[-1]] = value(data[keys[-1]]) if callable(value) else value
    return change


def _swap(letter, other):
    """Exchange the first cell with this letter."""
    def change(data):
        row = next(i for i, line in enumerate(data["terrain"]) if letter in line)
        data["terrain"][row] = data["terrain"][row].replace(letter, other, 1)
    return change


DAMAGE = {
    "seed": _set("seed", value=9), "seed type": _set("seed", value="8"), "negative seed": _set("seed", value=-1),
    "setting out of range": _set("config", "forest_density", value=5000), "unknown size": _set("config", "size", value="HUGE"),
    "cols": _set("cols", value=60), "row missing": _set("terrain", value=lambda rows: rows[:-1]),
    "short row": _set("terrain", 3, value=lambda row: row[:-1]), "unknown letter": _set("terrain", 3, value=lambda row: "?" + row[1:]),
    "road removed": _swap("=", "g"), "water where trees are": _swap("d", "w"), "house without walls": _swap("H", "g"),
    "wind": _set("weather", "wind", value="UP"), "humidity": _set("weather", "humidity", value=400),
    "temperature type": _set("weather", "temperature", value=20.5), "name type": _set("name", value=5), "empty name": _set("name", value=""),
    "control characters": _set("name", value="a\nb"), "long name": _set("name", value="x" * 200),
    "house outside": _set("houses", 0, 0, value=39), "house size": _set("houses", 0, 2, value=30),
    "house twice": _set("houses", value=lambda houses: houses + houses[:1]), "house missing": _set("houses", value=lambda h: h[1:]),
    "cell outside": _set("cells", 0, "at", value=[400, 0]), "cell negative": _set("cells", 0, "at", value=[-1, 0]),
    "growth": _set("cells", 0, "growth", value=7), "growth type": _set("cells", 0, "growth", value="much"),
    "plantable": _set("cells", 0, "plantable", value=1),
    "props": _set("cells", 0, "props", value=[[0.5, 0.5, 9, 0, 0]]), "too many props": _set("cells", 0, "props", value=[[0, 0, 0, 0, 0]] * 50),
    "firebreak missing": _set("firebreaks", value=lambda f: f[1:]), "firebreak on road": _set("firebreaks", 0, "terrain", value="ROAD"),
    "cells type": _set("cells", value=None), "houses type": _set("houses", value={"a": 1}),
    **{f"no {key}": (lambda key: lambda data: data.pop(key))(key) for key in
       ("name", "seed", "config", "cols", "rows", "weather", "houses", "terrain", "cells", "firebreaks")},
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_damaged_scenarios_are_refused(document, damage):
    data = copy.deepcopy(document)
    scenario_from_dict(copy.deepcopy(data))
    DAMAGE[damage](data)
    with pytest.raises(ScenarioError) as error:
        scenario_from_dict(data)
    assert 5 < len(str(error.value)) < 160


def test_a_failed_save_keeps_the_old_file(small, tmp_path, monkeypatch):
    path = tmp_path / "a.json"
    save_scenario(path, small, NORMAL, "A")
    before = path.read_bytes()

    def fail(*_):
        raise PermissionError(13, "Access denied")

    monkeypatch.setattr("firemind.world.scenario.os.replace", fail)
    with pytest.raises(ScenarioError, match="Access denied"):
        save_scenario(path, small, NORMAL, "B")
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["a.json"]


# --- Names and list -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [("My map 2", "My map 2.json"), ("a/b\\c:d*?", "a_b_c_d__.json"), ("..", "__.json"),
                                            ("con", "con_.json"), ("LPT1", "LPT1_.json"), ("  ", "scenario.json"), ("Wald ä", "Wald ä.json")])
def test_file_names_are_safe(name, expected):
    assert file_name(name) == expected


def test_the_list_shows_only_scenarios_newest_first(document, tmp_path):
    import os
    for i, name in enumerate(("old", "new")):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({**document, "name": name}), encoding="utf-8")
        os.utime(path, (1000 + i, 1000 + i))
    (tmp_path / "other.json").write_text("{}")
    (tmp_path / "notes.txt").write_text("hello")
    assert [(entry.name, entry.details) for entry in list_scenarios(tmp_path)] == [("new", "Small map, seed 8"), ("old", "Small map, seed 8")]
