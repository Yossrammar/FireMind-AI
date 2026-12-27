# Roadmap

"Implemented" means the code is finished and its automated tests pass.
"Approved" is set only after the user has tested the phase personally.

| Phase | Content | Implemented | Approved by user |
|---|---|---|---|
| 1 | Project foundation and graphical interface | Yes | Yes (2026-12-27) |
| 1.5.1 | Advanced map generation | Yes | Yes (2026-12-27) |
| 1.5.2 | Environment presets | Yes | Yes (2026-12-27) |
| 2 | Cellular automata and simulation engine | In progress | No |
| 2.1.2 - 2.1.3 | Fire engine and its connection to the map | Yes | Yes (all six manual checks passed) |
| 2.1.4 | Animated flames, smoke, embers and light | Yes | Yes |
| 2.1.5 | Burned terrain and destroyed buildings | Yes | Yes |
| 2.1.6 | Independent validation of the fire engine | Yes | Yes |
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
