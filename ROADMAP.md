# Roadmap

"Implemented" means the code is finished and its automated tests pass.
"Approved" is set only after the user has tested the phase personally.

| Phase | Content | Implemented | Approved by user |
|---|---|---|---|
| 1 | Project foundation and graphical interface | Yes | Yes (2026-12-27) |
| 1.5.1 | Advanced map generation | Yes | Yes (2026-12-27) |
| 1.5.2 | Environment presets | Yes | Yes (2026-12-27) |
| 2 | Cellular automata and simulation engine | No | No |
| 3 | Machine Learning | No | No |
| 4 | Fuzzy Logic | No | No |
| 5 | Expert System | No | No |
| 6 | A* search and optimization | No | No |
| 7 | Hybrid integration and Human vs AI | No | No |
| 8 | Experiments, optimization and academic delivery | No | No |

**Phase 1 is completed and personally approved by the user, including 1.5.1 and 1.5.2 (version 0.1.0).**
Phase 2 has not been started and needs an explicit request.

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
