# FireMind AI

Educational 2D wildfire simulation and explainable hybrid AI application.

**Version 0.1.0: Phase 1 is complete.** The application generates, displays and inspects forest maps.
Fire simulation and AI modules belong to later phases and are not included yet
(see [ROADMAP.md](ROADMAP.md)).

## Features

- Procedural forest maps in three sizes; the same seed and settings always recreate the same map
- Rivers, roads, junctions, bridges, villages, forests, bushes and rocks, each adjustable
- Seven environment presets with their own natural colours, plus Random and Custom
- Detailed top-down graphics drawn entirely by the program, with animated water
- Smooth zoom at the cursor, panning, optional grid, fullscreen and resizable window
- Cell inspection, terrain legend and statistics counted from the actual map data
- Reset to the original map and copying of the seed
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
| Click | Inspect a cell |
| `N` | Open the New Map settings |
| `D` or dice button | Instant random map with default settings |
| `R` | Reset the map to its seed and settings |
| `F` / `C` | Fit map / reset camera to 100% |
| `G` | Show or hide the grid |
| `F11` | Fullscreen |
| `Esc` | Cancel the dialog, leave fullscreen or clear the selection |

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

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q                              # complete suite, about one minute
.\.venv\Scripts\python.exe -m pytest -q tests/test_environments.py   # a single file
```

The tests use an off-screen display and open no windows. Run the complete suite in one process before
accepting a change.

## Structure

```
main.py                 entry point
firemind/
  config.py             colours, sizes, limits
  app.py                window, events, main loop
  state.py              application state (no pygame)
  camera.py             world <-> screen conversion, zoom, pan (no pygame)
  world/                settings, environments, terrain types, river/road network, generator, statistics (no pygame)
  rendering/            colour palettes, ground painting, sprites, water animation, world renderer
  ui/                   layout, theme, icons, widgets, interface panels, New Map dialog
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
