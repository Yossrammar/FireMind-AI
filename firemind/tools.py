"""Map tools: what a click on the map does. Contains no drawing code and does not import pygame.

A tool is one class. Most tools are used by a click; a tool with `draws = True` draws lines of cells
while the left button is held. To add another one later, write its class and append it to TOOLS: the
button, shortcut, cursor, outline and messages all follow from its attributes.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from firemind.config import FIRE, TEXT, WARNING
from firemind.simulation.fire_state import FireState
from firemind.simulation.firebreaks import building_problem, removal_problem
from firemind.world.terrain import FOREST_TYPES, TERRAIN_INFO
from firemind.world.world_map import Cell, Content

if TYPE_CHECKING:
    from firemind.state import AppState


class MapTool:
    label = ""
    icon = ""
    shortcut = ""      # a single letter
    tooltip = ""
    hint = ""          # shown in the status bar while the tool is active
    cursor = "arrow"   # mouse pointer over cells where the tool can be used
    draws = False      # True: draw() is used instead of use(), for all cells the mouse passes
    outline = TEXT, 110  # colour and opacity of the frame around the cell under the mouse

    def problem(self, state: AppState, cell: Cell) -> str | None:
        """Why the tool cannot be used on this cell, or None if it can."""
        return None

    def use(self, state: AppState, cell: Cell | None) -> str | None:
        """Carry out a click; `cell` is None beside the map. Returns a message for the status bar."""
        raise NotImplementedError

    def draw(self, state: AppState, cells: Iterable[Cell]) -> dict[Cell, Content]:
        """Change all cells where this is possible. Returns the new content of the changed ones."""
        raise NotImplementedError

    def summary(self, count: int) -> str:
        """Message after `count` cells were changed by one movement of the mouse."""
        return ""


class InspectTool(MapTool):
    """Only looks: it changes the selection and nothing else."""

    label, icon, shortcut = "Inspect", "inspect", "I"
    tooltip = "Show information about a cell"

    def use(self, state: AppState, cell: Cell | None) -> None:
        state.select(cell)


class IgniteTool(MapTool):
    label, icon, shortcut = "Ignite", "flame", "F"
    tooltip = "Start fires in the forest"
    hint = "Ignite: click forest to start a fire"
    cursor = "crosshair"
    outline = FIRE, 200

    def problem(self, state: AppState, cell: Cell) -> str | None:
        if state.can_ignite(*cell):
            return None
        terrain = state.world.terrain_at(*cell)
        if terrain not in FOREST_TYPES:
            return f"{TERRAIN_INFO[terrain].label}: only forest can be ignited"
        if state.fire.simulation.state_at(*cell) == FireState.BURNED:
            return "This cell has already burned"
        return "This cell is already on fire"

    def use(self, state: AppState, cell: Cell | None) -> str | None:
        if cell is None:
            return None
        problem = self.problem(state, cell)
        if problem is None:
            state.ignite(*cell)
        return problem or f"Fire started at {cell[0]}, {cell[1]}"


class FirebreakTool(MapTool):
    label, icon, shortcut = "Firebreak", "shovel", "B"
    tooltip = "Clear a strip of vegetation that fire cannot cross"
    hint = "Firebreak: hold and drag to clear vegetation"
    cursor = "crosshair"
    outline = WARNING, 200
    draws = True

    def problem(self, state: AppState, cell: Cell) -> str | None:
        return building_problem(state.world, state.fire.simulation, cell)

    def draw(self, state: AppState, cells: Iterable[Cell]) -> dict[Cell, Content]:
        return state.build_firebreaks(cells)

    def summary(self, count: int) -> str:
        return f"Firebreak: {count} cell{'s' if count != 1 else ''} cleared"


class RestoreTool(FirebreakTool):
    label, icon, shortcut = "Restore", "sprout", "X"
    tooltip = "Remove firebreaks and bring back their vegetation"
    hint = "Restore: hold and drag over firebreaks to remove them"

    def problem(self, state: AppState, cell: Cell) -> str | None:
        return removal_problem(state.world, state.fire.simulation, cell)

    def draw(self, state: AppState, cells: Iterable[Cell]) -> dict[Cell, Content]:
        return state.remove_firebreaks(cells)

    def summary(self, count: int) -> str:
        return f"Vegetation restored in {count} cell{'s' if count != 1 else ''}"


INSPECT, IGNITE, FIREBREAK, RESTORE = InspectTool(), IgniteTool(), FirebreakTool(), RestoreTool()
TOOLS = (INSPECT, IGNITE, FIREBREAK, RESTORE)  # in the order of their buttons; the first one is active at the start
