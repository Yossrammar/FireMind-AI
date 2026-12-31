# FireMind AI: permanent project instructions

Educational 2D wildfire simulation with explainable hybrid AI. Python 3.12, pygame, numpy, Windows 11.

## Rules

- Work only on explicitly requested phases.
- Stop at the end of every phase and wait for user approval.
- Never automatically start the next phase.
- Each AI module must have a standalone testing interface and automated tests before integration.
- Machine Learning, Fuzzy Logic, Expert System and A* must each be independently tested and approved by the user.
- Keep algorithms understandable for a university student.
- Use clear naming, modular functions and concise comments explaining important logic.
- Preserve validated functionality and visual identity.
- Never commit, push, publish or deploy without explicit approval.
- Never fabricate model results or simulation statistics.
- Maintain offline functionality.
- Update ROADMAP.md after each completed step, distinguishing implementation from user approval.

## Commands (PowerShell, from the project root)

- Run: `.\.venv\Scripts\python.exe main.py` (optional: `--seed 42`)
- Test: `.\.venv\Scripts\python.exe -m pytest`

## Architecture

- `firemind/world/`, `firemind/simulation/`, `camera.py`, `state.py`, `tools.py` and `editor.py` must not import pygame.
- Rendering only reads world data. `App.update(dt)` changes state, `App.render()` draws it.
- The logical grid (`WorldMap.terrain`, `tree_count`) is the source of truth for statistics.
- The fire never changes the terrain. `FireSimulation.state` holds the fire states; a tick reads only the previous grid.
- Fire ticks run only through `SimulationRunner` (fixed time step), never once per frame. The speed only changes how
  quickly time is collected there; it never skips ticks and never affects the animation.
- What a click on the map does is defined by the tools in `firemind/tools.py` (no pygame). A new tool is a class
  appended to `TOOLS`; buttons, shortcut, cursor, outline and messages follow from its attributes.
- The map editor (`firemind/editor.py`) works on a draft copy; `App.editor` exists only in Editor Mode. The original map
  and the simulation are not touched before changes are applied. `App._fire_ready` is False while editing. Panel:
  `ui/editor_panel.py`, pictures: `rendering/editor_art.py`, cut from the sample world in `world/sample.py`.
- All editor tools, undo and redo only say which terrain cells and which houses the draft shall have; `MapEditor._set` does
  the rest. A stroke between `begin_stroke()` and `end_stroke()` is one undo step.
- Painted cells follow the rules of the generator (`create_cell_props`, `world/planting.py`) and depend only on seed,
  cell, terrain and the houses around it. `MapEditor.changes` holds the draft; `App.apply_edits` makes it the map. Never regenerate for edits.
- `rendering/map_painter.py` paints the healthy map, as a whole or any part of it. After an edit only the cells within
  `EDIT_REACH` are painted again; an edited map must look and burn like the same map painted from scratch (tested).
  The brush and the eraser share `MapEditor.paint`. Erased cells are copied back from the unedited picture, not painted.
  Edits that wait for a later frame (`WorldRenderer.pending_cells`) are shown as a preview until then.
  The burned version of edited blocks is prepared after applying, step by step (`BurnedLandscape._prepare_block`).
- The painter and the renderer always keep the generated map as `world`; edits, houses and firebreaks are applied on top.
  Painted water, filled rivers and firebreaks get smooth shapes from `rendering/cell_shapes.py`.
- `WorldRenderer.note_work(ms)`: edits report their time, and the frame then paints less.
- Firebreaks are terrain (`Terrain.FIREBREAK`); `WorldMap.cleared` remembers what stood there. Their rules are in
  `simulation/firebreaks.py`, which does not know who asks (user now, AI later). They may be built during a fire
  (`WorldRenderer.change_cells`), but only removed before it.
- `FireSimulation(...)` alone is the uniform model for tests; `FireSimulation.for_world()` is the complete one with fuel
  (`fuel.py`) and weather (`weather.py`). `tests/test_fire_validation.py` contains a second, independent simulator:
  a changed rule has to be changed there, too. All effects are factors of one probability, limited per neighbour.
- Scenarios (`world/scenario.py`) are validated JSON. Every new kind of map content must be saved, checked when loading and
  covered by `tests/test_scenario.py`; a changed format needs a new version number.
- `AppState.unsaved` marks work that is not in a file. Whatever discards a map goes through `App._ask_before_losing_changes`.
- For Machine Learning use `simulation/headless.py`, `observation.py` and `snapshots.py`. Observations contain only the
  present, targets only the future; the seed and other metadata are never input features. Split data by map seed.
- Small dialogs derive from `ui/dialog.py` and are listed in `App._dialogs`.
- Fire effects (`rendering/fire_effects.py`) only read the simulation and use their own random generator and clock.
  Never use `FireSimulation._random` for visuals.
- Burned land (`rendering/burned_landscape.py`) is painted into copies of the cached map, block by block. Whole objects
  are exchanged; roads, water and bridges are protected by the opacity of the scorched ground, not by cells.
  Its variation depends only on the map seed and the position (`cell_random`).
- Draw work caused by a tick is spread over several frames; keep single frames below 16 ms.
- A map depends only on its seed and its `MapConfig`; the same pair always recreates the same map.
- Environments are defined once: settings and plant distribution in `firemind/world/environment.py`, colours in
  `firemind/rendering/palettes.py`. Generator and renderer must not contain special cases for single environments.
- Setting ranges, validation and the meaning of the percentages are defined in `firemind/world/map_config.py`.
- Colours, sizes and limits belong in `firemind/config.py`.
- Do not use `pygame._sdl2.video.Window`: a temporary Window object crashes pygame 2.6.1.
- Never cache pygame objects that die with `pygame.quit()` (fonts, the display surface) without releasing them on quit;
  see `font()` in `firemind/ui/theme.py`. Ordinary surfaces may be cached.
- Before reporting test results, run the complete suite in one process: `python -m pytest -q`. Running files
  separately hides problems caused by shared state.
