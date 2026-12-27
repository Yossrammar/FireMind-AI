"""Play, pause and single steps. Converts real time into simulation ticks."""

from firemind.simulation.engine import FireSimulation


class SimulationRunner:
    """Runs a simulation at a fixed number of ticks per second.

    Every frame reports how much time has passed. The time is collected and a tick
    is made whenever a full tick interval is available. A fast computer therefore
    draws more frames between two ticks, but gets exactly the same ticks.
    """

    def __init__(self, simulation: FireSimulation):
        self.simulation = simulation
        self.paused = True
        self._waiting = 0.0  # part of the next tick that has already passed (0..1)

    def toggle(self) -> None:
        self.paused = not self.paused

    def advance(self, seconds: float) -> None:
        if self.paused:
            return
        self._waiting += seconds * self.simulation.parameters.ticks_per_second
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
        self.simulation.reset()
        self.paused = True
        self._waiting = 0.0

    def _tick(self) -> None:
        was_active = self.simulation.is_active
        self.simulation.step()
        if was_active and not self.simulation.is_active:
            self.paused = True  # the fire is out: keep the final tick count on display
            self._waiting = 0.0  # left-over time must not be added to a later fire
