# FireMind AI

Educational 2D wildfire simulation and explainable hybrid AI application.

**Current state: Phase 2 implemented, waiting for the user's approval.** The application generates, edits and saves
forest maps and simulates fire on them with a Cellular Automaton that reacts to vegetation and weather. The AI
modules belong to later phases and are not included yet (see [ROADMAP.md](ROADMAP.md)).

The fire model is a simplified educational approximation. It is not a scientifically validated wildfire forecast.

## Features

- Procedural forest maps in three sizes; the same seed and settings always recreate the same map
- Rivers, roads, junctions, bridges, villages, forests, bushes and rocks, each adjustable
- Seven environment presets with their own natural colours, plus Random and Custom
- Detailed top-down graphics drawn entirely by the program, with animated water
- Smooth zoom at the cursor, panning, optional grid, fullscreen and resizable window
- Map editor: paint vegetation, water and rocks with a round brush (1, 3, 5 or 7 cells wide), build and remove houses,
  erase, undo and redo. Roads and bridges are protected
- Map tools: Inspect shows a cell, Ignite starts fires, Firebreak clears strips of land (also during a fire), Restore
  brings their vegetation back
- Scenarios are saved to and loaded from local files; unsaved work is never discarded without a question
- Weather: wind from eight directions, temperature, humidity and five presets
- Live statistics during a fire and a summary when it is out
- Simulations without a window, with NumPy access to all values and export of training snapshots
- Cell inspection, terrain legend and statistics counted from the actual map data
- Reset to the original map and copying of the seed
- Reproducible fire simulation with a control bar: play, pause, single steps, reset and six speeds
- Animated flames, smoke, embers and firelight that adapt to the vegetation
- Permanent destruction: charred forests, scorched ground, damaged houses and ruins
- Works offline

## Installation

Requires Windows and Python 3.12. In PowerShell, from the project folder:

```powershell
python -m venv .venv                                          # only if .venv does not exist
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements.txt` contains only what is needed to run the application. After installation no
Internet connection is needed.

## Run

```powershell
.\.venv\Scripts\python.exe main.py              # random map
.\.venv\Scripts\python.exe main.py --seed 42    # a specific map with default settings
```

With the virtual environment activated (`.\.venv\Scripts\Activate.ps1`), `python main.py` is enough.

## Controls

| Input | Action |
|---|---|
| Mouse wheel, `+`, `-` | Zoom (the wheel zooms at the cursor) |
| Drag, arrow keys | Pan |
| Click | Use the active tool: inspect a cell or set forest on fire |
| `I` / `F` / `B` / `X` or the buttons under Map tools | Inspect (default) / Ignite / Firebreak / Restore |
| Firebreak or Restore: hold and drag | Clear a strip, or bring it back. The right or middle button moves the map |
| Map / Fire / Weather on the right | Statistics of the map, live statistics, weather controls |
| `Ctrl+S` / `Ctrl+O` or the buttons at the top | Save / load a scenario |
| `Space` or play button | Play or pause the fire simulation (it starts paused) |
| `N` or step button | Advance one tick while paused |
| `R` or flame button | Reset the fire and return to Inspect; the edited map, firebreaks, weather, camera and speed stay |
| `0.25×` to `8×` below the map | Speed of the simulation (default `1×`) |
| `M` | Open the New Map settings |
| `E` or Edit Map button | Open the map editor (asks before a fire is reset) |
| `D` or dice button | Instant random map with default settings |
| Reset button | Restore the generated map (without edits and firebreaks), camera and fire |
| `Home` / `C` | Fit map / reset camera to 100% |
| `G` | Show or hide the grid |
| `F11` | Fullscreen |
| `Esc` | Cancel the dialog or the editor; otherwise return to Inspect and clear the selection; if there is nothing to undo, leave fullscreen |

In the map editor:

| Input | Action |
|---|---|
| Left button, click or hold and drag | Paint with the terrain chosen in the palette. Cells marked in red are protected and skipped |
| Building | Click free land to build a house of the chosen size, click a house to remove it |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo. A complete drag is one step |
| Eraser | Bring cells back to how they were when the editor was opened |
| `[` and `]` or Brush size | Smaller or larger brush (or house) |
| Right or middle button and drag, arrow keys | Pan |
| Apply Changes | Use the edited map: new statistics, unburned forest. Reset Fire keeps the edits |
| Cancel or `Esc` | Discard all changes since the editor was opened |

A house needs free land: no water, road or other house beside it, and one cell to the border of the map. Water keeps
one cell away from houses and roads.

## Scenarios

`Ctrl+S` saves the map with its seed, settings, vegetation, houses, firebreaks and weather as a JSON file (version 1) in the
folder `scenarios`. A running fire is not part of it. When a file is loaded, the program generates the map again from the seed, applies
the saved differences and compares the result, so the picture and every later fire are the same as before. Damaged
files are refused with an explanation, and the present map stays. JSON contains only data: a file can never run code.

## Map settings

| Setting | Range | Default | Meaning |
|---|---|---|---|
| Map size | Small 40x30, Medium 60x40, Large 90x60 | Medium | Columns x rows |
| Forest density | 10-90% | 65% | Share of the plantable land covered by forest |
| Dense forest share | 0-100% | 62% | Share of the forest cells that are dense; the rest is sparse |
| Rock density | 0-30% | 4% | Share of the plantable land covered by rocks |
| Bush density | 0-80% | 20% | Share of the remaining open land covered by bushes |
| Villages / rivers / roads | 0-3 / 0-3 / 0-4 | 1 each | Exact number on the map |

*Plantable land* is every cell where a tree can stand: not water, road, bridge or house, and not the
narrow strip next to them. "Forest cover" in the statistics panel is a different number: it compares
the forest with the **whole** map, so it is lower than the forest density.

Forest and rocks share the same land. If they add up to more than 100%, the dialog explains the
problem and does not generate a map.

## Environments

| Environment | Forest | Character |
|---|---|---|
| Mixed Woodland (default) | 45-65% | Balanced vegetation and infrastructure |
| Mediterranean Forest | 50-70% | Olive greens, warm grass, pale limestone, lavender |
| Dense Forest | 80-90% | Deep greens, large closed forests |
| Dry Grassland | 10-25% | Golden grass, small groves, at most one narrow river |
| Rocky Woodland | 30-50% | Muted greens, bare stone, many rocks |
| Riverside Forest | 55-75% | Fresh greens, two or three rivers with forest on the banks |
| Rural Settlement | 25-45% | Light pastures, two or three villages, three or four roads |

- Choosing an environment fills in all settings. Nothing is generated until you press Generate Map.
- Changing a value by hand switches the list to **Custom**; the colours stay. The **Landscape** row
  changes colours and plants without touching the numbers.
- **Random** (and the Randomize button) picks a size, an environment, values that are typical of it,
  and a seed.

Presets are defined in `firemind/world/environment.py`, colours in `firemind/rendering/palettes.py`.

## Fire simulation

Every cell has a terrain, which never changes, and a fire state:

```
UNBURNED -> IGNITING (2 ticks) -> BURNING (4 to 12 ticks) -> SMOLDERING (4 ticks) -> BURNED
```

- Only burning cells spread fire, to their eight neighbours. Each burning neighbour ignites a cell with the chance

  `p = 0.3 x vegetation x temperature and humidity x wind`, limited to at most 0.9

  per tick. A cell stays unburned only if all neighbours fail: the product of all `1 - p`. Fire advances at most
  one cell per tick, however strong the wind is.
- The vegetation decides how easily and how long a cell burns. While it burns, its fuel is used up:

  | Vegetation | Fuel | Ignition factor | Burning time |
  |---|---|---|---|
  | Grassland | 0.25 | 1.25 | 4 ticks |
  | Bushes | 0.50 | 1.10 | 6 ticks |
  | Sparse forest | 0.75 | 1.00 | 8 ticks |
  | Dense forest | 1.00 | 0.90 | 12 ticks |

- Water, rocks, roads, bridges and buildings are `NON_FLAMMABLE`. Firebreaks are bare earth without fuel (`CLEARED`).
- Temperature and humidity: `exp(0.03 x (T - 20) - 0.02 x (H - 40))`, so 1 at 20 °C and 40%.
- Wind: `exp(speed / 40 x cos(angle))`, where the angle lies between the wind and the direction in which the fire
  spreads. At 40 km/h fire is 2.7 times as likely with the wind and 0.37 times against it. The direction is where the wind
  comes *from*; the arrow shows where it blows.
- One tick stands for one minute of simulated time. This is an agreed scale, not a measured one.
- All cells change at the same moment: a tick reads the old grid and writes a second one.
- Houses are tracked separately. Each burning cell touching a house adds 1 heat per tick. A heated house is
  damaged, at 24 heat it is destroyed. Houses do not spread fire.
- There are 5 ticks per second at any frame rate. The speed control changes this to 1.25 (0.25×) up to 40 (8×)
  ticks per second. No tick is ever left out, so the fire is the same at every speed. The map seed also drives the fire: the same ignitions at the
  same ticks always give the same result.

Flames, smoke, embers and light are decoration: they read the fire states but never influence them. They
stand still while the simulation is paused. Under heavy load the number of flames and particles is reduced
automatically.

Burned land stays burned until the fire is reset. The renderer paints a second, scorched version of the ground
when a map is loaded. During a fire only the blocks of 5 x 5 cells that changed are painted again, with charred
trees and ruins in place of the healthy ones, so a burned map is as fast as a healthy one.

The parameters are defined in `firemind/simulation/fire_state.py`, `fuel.py` and `weather.py`, the spread rule in `spread.py`.

| Weather preset | Wind | Temperature | Humidity |
|---|---|---|---|
| Normal | calm | 20 °C | 40% |
| Hot and dry | south, 10 km/h | 34 °C | 25% |
| Windy | west, 45 km/h | 22 °C | 30% |
| Humid | south-west, 10 km/h | 16 °C | 85% |
| Extreme | west, 45 km/h | 45 °C | 5% |

## Simulations without a window

```python
from firemind.simulation.headless import HeadlessSimulation
from firemind.simulation.snapshots import record_snapshots, save_snapshots
from firemind.simulation.weather import WEATHER_PRESETS

fire = HeadlessSimulation.create(seed=42, weather=WEATHER_PRESETS["Windy"])
fire.ignite_random(2, seed=1)            # or fire.ignite(col, row)
fire.advance(50)                         # or fire.run() until the fire is out
numbers = fire.observe()                 # NumPy arrays: terrain, fuel, fire states, neighbours, weather ...
print(fire.statistics())

fire.reset()
fire.ignite_random(2, seed=1)            # the same fire again
snapshots = record_snapshots(fire, ticks=60, horizon=5, interval=5)
save_snapshots("fire.npz", snapshots)
```

A snapshot keeps `inputs` (what is known at tick t, see `observation.py`) strictly apart from `targets` (what is true `horizon` ticks later).
The same from the command line:

```powershell
.\.venv\Scripts\python.exe -m firemind.simulation.headless --seed 42 --weather Windy --ticks 60 --output fire.npz
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q                              # complete suite, about eight minutes
.\.venv\Scripts\python.exe -m pytest -q tests/test_environments.py   # a single file
.\.venv\Scripts\python.exe -m pytest -v tests/test_fire_validation.py  # 60 complete fires against a second simulator
.\.venv\Scripts\python.exe tests\benchmark_rendering.py               # drawing speed, opens a fullscreen window
```

The tests use an off-screen display and open no windows; only the benchmark does. Run the complete suite in one process before
accepting a change.

## Structure

```
main.py                 entry point
firemind/
  config.py             colours, sizes, limits
  app.py                window, events, main loop
  state.py              application state (no pygame)
  camera.py             world <-> screen conversion, zoom, pan (no pygame)
  tools.py, editor.py   map tools and map editor (no pygame)
  world/                settings, environments, terrain types, generator, statistics, scenario files (no pygame)
  simulation/           fire states, fuel, weather, spread rule, engine, firebreaks, house damage, timing, live statistics,
                        observation, headless simulation, snapshots (no pygame)
  rendering/            fire effects, burned landscape, colour palettes, ground and map painting, sprites, water animation, world renderer
  ui/                   layout, theme, icons, widgets, interface panels, dialogs
  utils/                noise, drawing and SDL helpers
tests/                  automated tests
```

## How it works

1. **Generation.** A seed starts a random generator. Sine waves form the rivers and roads. Each one
   has its own lane, so rivers never touch and every road crosses a river at most once, on a bridge.
   Houses are placed near the roads. Smooth noise ranks the remaining cells, and the best ones become
   forest until the chosen density is reached. The result is a grid plus the position of every tree.
2. **Rendering.** The ground is painted with numpy from distances and noise instead of squares.
   Procedural sprites are placed on top. The finished picture is cached; each frame only copies the
   visible part and draws water ripples, selection and interface.
