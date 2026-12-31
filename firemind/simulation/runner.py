"""Play, pause, speed and single steps. Converts real time into simulation ticks."""

from enum import Enum

import numpy as np

from firemind.config import SIMULATION_SPEEDS
from firemind.simulation.engine import FireSimulation
from firemind.simulation.fire_state import FireState


class SimulationStatus(Enum):
    READY = "Ready"                # nothing has been simulated yet
    RUNNING = "Running"
    PAUSED = "Paused"
    EXTINGUISHED = "Extinguished"  # there was a fire and it has gone out


class SimulationRunner:
    """Runs a simulation at a fixed number of ticks per second.

    Every frame reports how much time has passed. The time is collected and a tick
    is made whenever a full tick interval is available. A fast computer therefore
    draws more frames between two ticks, but gets exactly the same ticks.

    The speed only changes how quickly the time is collected. At 8x the ticks follow
    each other faster, but none is left out, so the fire is the same at every speed.
    """

    def __init__(self, simulation: FireSimulation):
        self.simulation = simulation
        self.paused = True
        self.speed = 1
        self._waiting = 0.0  # part of the next tick that has already passed (0..1)

    def toggle(self) -> None:
        self.paused = not self.paused

    def set_speed(self, speed: float) -> None:
        """Takes effect at once. The part of the next tick that has already passed is kept."""
        if speed not in SIMULATION_SPEEDS:
            raise ValueError(f"speed must be one of {SIMULATION_SPEEDS}")
        self.speed = speed

    @property
    def status(self) -> SimulationStatus:
        if not self.paused:
            return SimulationStatus.RUNNING
        if self.simulation.tick == 0:
            return SimulationStatus.READY
        if self.simulation.is_active or not np.any(self.simulation.state == FireState.BURNED):
            return SimulationStatus.PAUSED
        return SimulationStatus.EXTINGUISHED

    def advance(self, seconds: float) -> None:
        if self.paused:
            return
        self._waiting += seconds * self.simulation.parameters.ticks_per_second * self.speed
        # The tiny tolerance absorbs rounding errors, e.g. twelve times 1/60 s is not exactly 0.2 s.
        while self._waiting >= 1 - 1e-9 and not self.paused:
            self._waiting = max(0.0, self._waiting - 1)
            self._tick()

    def step_once(self) -> bool:
        """One tick by hand. Only possible while paused."""
        if self.paused:
            self._tick()
        return self.paused

    def reset(self) -> None:
        """Back to tick 0, paused. The chosen speed stays."""
        self.simulation.reset()
        self.paused = True
        self._waiting = 0.0

    def _tick(self) -> None:
        was_active = self.simulation.is_active
        self.simulation.step()
        if was_active and not self.simulation.is_active:
            self.paused = True  # the fire is out: keep the final tick count on display
            self._waiting = 0.0  # left-over time must not be added to a later fire
