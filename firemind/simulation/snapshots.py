"""Record pairs of "now" and "later" for a future training set, and store them in a NumPy file.

A snapshot has two strictly separate parts:

    inputs   everything known at tick t (see observation.py)
    targets  what is true `horizon` ticks later

In the file their names begin with `input_` and `target_`. Neighbouring snapshots of one fire are very similar, so
training and test data must later be divided by map seed, never by single snapshots; the seed is in the metadata.
"""

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from firemind.simulation.fire_state import FireState
from firemind.simulation.headless import HeadlessSimulation

FORMAT, VERSION = "firemind-snapshots", 1

TARGETS = {
    "fire_state": "FireState of the cell at tick t + horizon",
    "ignited": "1 if the cell was unburned at tick t and has caught fire by tick t + horizon",
}


@dataclass(frozen=True)
class Snapshot:
    inputs: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]
    metadata: dict  # describes the run: seed, settings, weather ... Not meant as input of a model.


def create_targets(state_now: np.ndarray, state_later: np.ndarray) -> dict[str, np.ndarray]:
    caught = (state_now == FireState.UNBURNED) & ~np.isin(state_later, (FireState.UNBURNED, FireState.CLEARED))
    return {"fire_state": state_later.copy(), "ignited": caught.astype(np.uint8)}


def record_snapshots(simulation: HeadlessSimulation, ticks: int, horizon: int, interval: int = 1) -> list[Snapshot]:
    """Advance the simulation by up to `ticks` ticks and observe it every `interval` ticks.

    A snapshot is only kept if its future was really simulated. Recording never influences the fire.
    """
    if horizon < 1 or interval < 1:
        raise ValueError("horizon and interval must be at least 1")
    metadata = _describe(simulation, horizon)
    waiting: deque[dict[str, np.ndarray]] = deque()  # observations whose future is not known yet
    snapshots = []
    for step in range(ticks + 1):
        while waiting and simulation.tick - int(waiting[0]["tick"]) == horizon:
            inputs = waiting.popleft()
            snapshots.append(Snapshot(inputs, create_targets(inputs["fire_state"], simulation.fire.state), metadata))
        if step == ticks or not (simulation.is_active or waiting):
            break
        if step % interval == 0 and simulation.is_active:
            waiting.append(simulation.observe())
        simulation.fire.step()  # also after the last flame, until the future of all observations is known
    return snapshots


def _describe(simulation: HeadlessSimulation, horizon: int) -> dict:
    world, weather, config = simulation.world, simulation.fire.weather, simulation.world.config
    return {"seed": world.seed, "size": config.size.name, "environment": config.environment.name,
            "settings": config.values, "horizon": horizon, "parameters": asdict(simulation.fire.parameters),
            "weather": {"wind": weather.wind.name, "wind_speed": weather.wind_speed,
                        "temperature": weather.temperature, "humidity": weather.humidity},
            "ignitions": [list(entry) for entry in simulation.fire.ignitions]}


def save_snapshots(path: Path, snapshots: list[Snapshot]) -> None:
    """Write snapshots of ONE run to a compressed .npz file. The first axis of every array is the snapshot."""
    if not snapshots:
        raise ValueError("there are no snapshots to save")
    arrays = {f"{kind}_{name}": np.stack([getattr(snapshot, f"{kind}s")[name] for snapshot in snapshots])
              for kind in ("input", "target") for name in getattr(snapshots[0], f"{kind}s")}
    header = {"format": FORMAT, "version": VERSION, **snapshots[0].metadata}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:  # an open file keeps the given name; numpy would append ".npz"
        np.savez_compressed(file, metadata=np.array(json.dumps(header)), **arrays)


def load_snapshots(path: Path) -> list[Snapshot]:
    """Read a file made by save_snapshots(). Nothing in the file is executed (no pickle)."""
    with np.load(path, allow_pickle=False) as file:
        metadata = json.loads(str(file["metadata"]))
        if metadata.pop("format", None) != FORMAT or metadata.pop("version", None) != VERSION:
            raise ValueError("This is not a snapshot file of this version")
        parts = {kind: {name.removeprefix(f"{kind}_"): file[name] for name in file.files if name.startswith(f"{kind}_")}
                 for kind in ("input", "target")}
    count = len(parts["input"]["tick"])
    return [Snapshot({name: values[i] for name, values in parts["input"].items()},
                     {name: values[i] for name, values in parts["target"].items()}, metadata) for i in range(count)]
