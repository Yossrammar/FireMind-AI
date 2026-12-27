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

- `firemind/world/`, `camera.py` and `state.py` must not import pygame.
- Rendering only reads world data. `App.update(dt)` changes state, `App.render()` draws it.
- The logical grid (`WorldMap.terrain`, `tree_count`) is the source of truth for statistics.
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
