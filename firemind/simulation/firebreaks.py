"""Building and removing firebreaks: strips of bare earth without fuel.

This module only contains the rules and carries them out. It does not know who asks for a firebreak: today it is
the user with the firebreak tool, later it can be an AI module. Both are bound by the same rules.
"""

from collections.abc import Iterable

from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState
from firemind.world.terrain import TERRAIN_INFO, VEGETATION, Terrain
from firemind.world.world_map import Cell, Content, WorldMap, props_by_cell, with_contents


def building_problem(world: WorldMap, simulation: FireSimulation, cell: Cell) -> str | None:
    """Why no firebreak can be built in this cell, or None if it is possible. Also allowed during a fire."""
    terrain = world.terrain_at(*cell)
    if terrain == Terrain.FIREBREAK:
        return "There already is a firebreak"
    if terrain not in VEGETATION:
        return f"{TERRAIN_INFO[terrain].label}: no firebreak possible here"
    state = simulation.state_at(*cell)
    if state == FireState.BURNED:
        return "This cell has already burned"
    return None if state == FireState.UNBURNED else "This cell is on fire"


def removal_problem(world: WorldMap, simulation: FireSimulation, cell: Cell) -> str | None:
    """Vegetation does not grow back during a fire, so firebreaks can only be removed before it starts."""
    if world.terrain_at(*cell) != Terrain.FIREBREAK:
        return "There is no firebreak here"
    if simulation.tick > 0 or simulation.is_active:
        return "Firebreaks can only be removed before the fire. Reset the fire first"
    return None


def build_firebreaks(world: WorldMap, simulation: FireSimulation, cells: Iterable[Cell]
                     ) -> tuple[WorldMap, dict[Cell, Content]]:
    """Clear all cells where this is allowed. Returns the new map and the new content of the changed cells."""
    cells = [cell for cell in dict.fromkeys(cells) if building_problem(world, simulation, cell) is None]
    if not cells:
        return world, {}
    props = props_by_cell(world)
    before = {cell: (world.terrain_at(*cell), props.get(cell, ())) for cell in cells}
    return _change(world, simulation, {cell: (Terrain.FIREBREAK, ()) for cell in cells}, {**world.cleared, **before})


def remove_firebreaks(world: WorldMap, simulation: FireSimulation, cells: Iterable[Cell]
                      ) -> tuple[WorldMap, dict[Cell, Content]]:
    """Bring back exactly the vegetation that stood there before."""
    cells = [cell for cell in dict.fromkeys(cells) if removal_problem(world, simulation, cell) is None]
    if not cells:
        return world, {}
    kept = {cell: content for cell, content in world.cleared.items() if cell not in cells}
    return _change(world, simulation, {cell: world.cleared[cell] for cell in cells}, kept)


def _change(world: WorldMap, simulation: FireSimulation, contents: dict[Cell, Content], cleared: dict[Cell, Content]
            ) -> tuple[WorldMap, dict[Cell, Content]]:
    world = with_contents(world, contents, cleared=cleared)
    simulation.change_terrain(world.terrain)
    return world, contents


def without_gaps(cells: list[Cell]) -> list[Cell]:
    """Fire also spreads diagonally. Where a line of cells continues at a corner, one more cell closes the gap."""
    result = cells[:1]
    for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
        if x0 != x1 and y0 != y1:
            result.append((x1, y0))
        result.append((x1, y1))
    return result
