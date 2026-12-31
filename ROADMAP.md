# Roadmap

"Implemented" means the code is finished and its automated tests pass.
"Approved" is set only after the user has tested the phase personally.

| Phase | Content | Implemented | Approved by user |
|---|---|---|---|
| 1 | Project foundation and graphical interface | Yes | Yes (2026-12-27) |
| 1.5.1 | Advanced map generation | Yes | Yes (2026-12-27) |
| 1.5.2 | Environment presets | Yes | Yes (2026-12-27) |
| 2 | Cellular automata and simulation engine | Yes | Pending |
| 2.1.2 - 2.1.3 | Fire engine and its connection to the map | Yes | Yes (all six manual checks passed) |
| 2.1.4 | Animated flames, smoke, embers and light | Yes | Yes |
| 2.1.5 | Burned terrain and destroyed buildings | Yes | Yes |
| 2.1.6 | Independent validation of the fire engine | Yes | Yes |
| 2.2.1 | Simulation controls and speed | Yes | Yes |
| 2.2.2 | Map tools: Inspect and Ignite | Yes | Yes |
| 2.2.3.1 | Map editor: interface and terrain palette | Yes | Yes |
| 2.2.3.2 | Map editor: vegetation painting | Yes | Yes |
| 2.2.3.3 | Map editor: brush sizes and eraser | Yes | Pending |
| 2.2.3.4 | Map editor: water, rocks, buildings, undo and redo | Yes | Pending |
| 2.2.4 | Manual firebreaks | Yes | Pending |
| 2.2.5 | Save and load scenarios | Yes | Pending |
| 2.3 | Weather, vegetation and fuel | Yes | Pending |
| 2.4 | Live statistics and results | Yes | Pending |
| 2.5 | Preparation for Machine Learning (no model) | Yes | Pending |
| 2.6 | Tests and optimization | Yes | Pending |
| 3 | Machine Learning | No | No |
| 4 | Fuzzy Logic | No | No |
| 5 | Expert System | No | No |
| 6 | A* search and optimization | No | No |
| 7 | Hybrid integration and Human vs AI | No | No |
| 8 | Experiments, optimization and academic delivery | No | No |

**Phase 1 is completed and personally approved by the user, including 1.5.1 and 1.5.2 (version 0.1.0).**

## Phase 1 steps

- [x] Project structure, dependencies and documentation
- [x] Seeded procedural map (river, road, bridge, village, forest, rocks, bushes)
- [x] Layered, cached rendering with animated water
- [x] Camera: zoom at cursor, pan, limits, fit and reset
- [x] Interface: bars, panels, legend, statistics, cell inspection, grid, fullscreen
- [x] Automated tests
- [x] User testing and approval

## Phase 1.5.1 steps

- [x] Map settings with validation (`MapConfig`)
- [x] Generator connected to every setting: size, densities, villages, rivers, roads
- [x] Several rivers, roads, junctions, bridges and villages; maps without any of them
- [x] "New Map" dialog and dice button for instant generation
- [x] Reset restores the exact seed and settings
- [x] Automated tests
- [x] User testing and approval

## Phase 1.5.2 steps

- [x] Central preset definitions: settings, ranges and plant distribution
- [x] Seven environments with their own natural colours, plus Random and Custom
- [x] Environment list and landscape selector in the "New Map" dialog
- [x] Scenario card with the active environment and a copy-seed button
- [x] Slightly brighter and larger secondary text
- [x] Fix: fonts are released on `pygame.quit()`, so repeated sessions no longer crash
- [x] Automated tests
- [x] User testing and approval

## Phase 2.1.2 and 2.1.3 steps

- [x] Fire states and duration counters, separate from the terrain
- [x] Synchronous, double-buffered Cellular Automaton with an 8-cell neighbourhood
- [x] Replaceable spread model, configurable parameters, seeded randomness
- [x] Village damage tracked per house, separate from the vegetation fire
- [x] Fixed time step, independent of the frame rate
- [x] Temporary controls: click to ignite, Space, N, R
- [x] Temporary overlay and fire statistics strip
- [x] Automated tests, engine tests without pygame
- [x] User testing and approval

## Phase 2.1.4 steps

- [x] Procedural flame animations in many sizes, with different phases per flame
- [x] Own look for igniting, burning and smoldering cells; burned cells unchanged until 2.1.5
- [x] Smoke, embers and sparks from fixed-size particle pools
- [x] Soft flickering light around the fire
- [x] Culling, work spread over several frames, automatic detail reduction
- [x] Effects separated from the simulation: own clock, own random generator
- [x] Automated tests and benchmark with more than 300 burning cells
- [x] User testing and approval

## Phase 2.1.5 steps

- [x] Scorched ground for every terrain type, following the real shape of rivers, roads and bridges
- [x] Charred trees, stumps, fallen logs, burned bushes and debris at the original places
- [x] Damaged houses and ruins with the original footprint, based on the existing damage states
- [x] Gradual change from healthy to burned while the fire passes
- [x] Only changed blocks of the map are painted again; reset restores the exact original
- [x] Automated tests and benchmark with more than 4,000 burned cells
- [x] User testing and approval

## Phase 2.1.6 steps

- [x] Second, independently written simulator agrees with the engine in 60 complete fires, tick by tick
- [x] Tests for corners, barriers, order of ignition, houses at the border, pausing at any moment
- [x] The complete application and the engine without graphics produce the same fire
- [x] Fix: time left over when a fire goes out is no longer added to the next fire
- [x] Rendering benchmark with about 100, 300 and 500 burning cells
- [x] Final check in the application: pause at the exact extinction tick, then ignition, resume and reset
- [x] User testing and approval

## Phase 2.2.1 steps

- [x] Control bar below the map: play/pause, single step, reset fire, speed, status, tick and fire statistics
- [x] Six speeds from 0.25x to 8x on the existing fixed time step, without skipped ticks
- [x] One row in wide windows, two rows in narrow ones
- [x] Tests: identical fires at every speed, buttons and keys in step, no clicks through to the map
- [x] User testing and approval

## Phase 2.2.2 steps

- [x] Extensible tool definitions (`firemind/tools.py`) with Inspect as the default and Ignite
- [x] Map tools card in the left panel, shortcuts `I` and `F`, `Esc` returns to Inspect; Fit map moved to `Home`
- [x] Reset fire, Reset, new maps and `Esc` always return to Inspect
- [x] Mouse pointer, orange outline and status messages show where a fire can be started
- [x] Tests: inspecting never ignites, valid and invalid cells, switching while running and paused
- [x] User testing and approval

## Phase 2.2.3.1 steps

- [x] Editor Mode with its own state and a draft copy of the map; button, shortcut `E` and indicator
- [x] Question before a fire is reset
- [x] Toolbox in place of the right sidebar: eight tools with pictures in the style of the map
- [x] Preview of the chosen terrain below the mouse; painting is marked as not available yet
- [x] Tests: entering and leaving changes neither the map nor the simulation nor the picture
- [x] User testing and approval

## Phase 2.2.3.2 steps

- [x] Painting dense forest, sparse forest, bushes and grassland with the rules, sprites and densities of the generator
- [x] Brush strokes without gaps (one cell wide); right and middle button move the map
- [x] Water, rocks, roads, bridges and buildings are protected; invalid mouse pointer and message
- [x] Only the surroundings of painted cells are painted again, healthy and burned, spread over several frames
- [x] Apply, Cancel and `Esc`; Reset Fire keeps the edits, the Reset button returns to the generated map
- [x] Tests: rules, strokes, protection, pictures, statistics, applying, cancelling, resets and fire on painted land
- [x] User testing and approval

## Phase 2.2.3.3 steps

- [x] Round brush, 1, 3, 5 or 7 cells wide; buttons in the sidebar, keys `[` and `]`
- [x] Preview of every cell a click changes; protected cells are red and crossed out
- [x] Strokes without gaps for all sizes; protected cells are skipped one by one; safe at the borders of the map
- [x] Eraser: cells return exactly to their state at the start of the editor session; the counter follows
- [x] Only affected regions are painted again; erased regions are copied back from the unedited picture
- [x] Tests: shape, preview, strokes, protection, eraser, counter, pictures, applying, cancelling, resets and fire
- [ ] User testing and approval

## Remaining Phase 2 steps (2.2.3.4 to 2.6)

- [x] Editor: water with natural banks, rocks, houses in four sizes with checked footprints, undo and redo per stroke
- [x] Firebreaks: drawing without gaps, also during a fire; bare earth in the picture; restoring before a fire
- [x] Scenarios: versioned JSON files with complete validation; question before unsaved work is lost
- [x] Weather: wind (eight directions and calm), temperature, humidity, five presets, indicator on the map
- [x] Vegetation: different fuel, ignition and burning time; fuel is used up during the fire
- [x] Live statistics beside the values at the start; summary with Restart, Inspect and New Map when the fire is out
- [x] Headless simulation, NumPy observations, snapshots with separate inputs and targets, command line
- [x] The independent second simulator was extended to the new rules and agrees with the engine in 60 complete fires
- [x] Fix: a new house that burned down immediately after editing could stop the program
- [ ] User testing and approval
