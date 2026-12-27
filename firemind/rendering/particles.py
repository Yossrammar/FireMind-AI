"""Pool of decorative particles (smoke, embers, sparks). No pygame, no simulation data.

The arrays have a fixed size and are reused, so nothing is allocated per particle and
the number of particles can never exceed the capacity. A particle stores only how it
was born. Its present position follows from its age, which makes the movement
independent of the frame rate.
"""

import numpy as np

# Column numbers of the particle table.
X, Y, BORN, LIFE, RISE, DRIFT, SWAY, PHASE, SIZE, STRENGTH = range(10)


class ParticlePool:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = np.zeros((capacity, 10), dtype=np.float32)
        self.variant = np.zeros(capacity, dtype=np.int32)
        self.clear()

    def clear(self) -> None:
        self.data[:, BORN] = -1e6  # born long ago with no lifetime: every slot is free
        self.data[:, LIFE] = 0

    def is_alive(self, time: float) -> np.ndarray:
        return time - self.data[:, BORN] < self.data[:, LIFE]

    def add(self, time: float, rows: np.ndarray, variants: np.ndarray) -> int:
        """Store new particles in free slots; what does not fit is dropped. Returns the number added."""
        free = np.flatnonzero(~self.is_alive(time))[:len(rows)]
        self.data[free] = rows[:len(free)]
        self.data[free, BORN] = time
        self.variant[free] = variants[:len(free)]
        return len(free)

    def positions(self, time: float) -> tuple[np.ndarray, ...]:
        """Living particles: slot numbers, x, y (in cells) and age (0 at birth .. 1 at the end)."""
        alive = np.flatnonzero(self.is_alive(time))
        p = self.data[alive]
        seconds = time - p[:, BORN]
        age = seconds / p[:, LIFE]
        sway = p[:, SWAY] * np.sin(p[:, PHASE] + seconds * 2.1) * np.minimum(seconds, 1)
        x = p[:, X] + p[:, DRIFT] * seconds + sway
        y = p[:, Y] - p[:, RISE] * seconds * (1 - 0.35 * age)  # rises quickly at first, then slower
        return alive, x, y, age
