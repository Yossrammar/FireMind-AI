"""Settings of a map. A seed plus a MapConfig always recreates the same map.

What the percentages mean
-------------------------
"Plantable land" is every cell where a tree can stand: not water, road, bridge
or house, and not the narrow safety strip next to them.

    forest_density   share of the plantable land covered by forest
    rock_density     share of the plantable land covered by rocks
    dense_share      share of the forest cells that are dense (the rest is sparse)
    bush_density     share of the open land left afterwards that becomes bushes

Forest and rocks share the same land, so together they cannot exceed 100 %.

`environment` decides the colours and the natural distribution of the plants.
`origin` tells where the seven numeric settings come from: from the preset of
that environment, from a random choice, or from the user.
"""

import random
from dataclasses import dataclass
from enum import Enum

from firemind.world.environment import PRESETS, Environment


class MapSize(Enum):
    SMALL = ("Small", 40, 30)
    MEDIUM = ("Medium", 60, 40)
    LARGE = ("Large", 90, 60)

    def __init__(self, label: str, cols: int, rows: int):
        self.label, self.cols, self.rows = label, cols, rows


class Origin(Enum):
    PRESET = "Preset"
    RANDOM = "Random"
    CUSTOM = "Custom"


# Allowed (minimum, maximum) of every numeric setting.
LIMITS = {
    "forest_density": (10, 90),
    "dense_share": (0, 100),
    "rock_density": (0, 30),
    "bush_density": (0, 80),
    "villages": (0, 3),
    "rivers": (0, 3),
    "roads": (0, 4),
}
LABELS = {
    "forest_density": "Forest density",
    "dense_share": "Dense forest share",
    "rock_density": "Rock density",
    "bush_density": "Bush density",
    "villages": "Villages",
    "rivers": "Rivers",
    "roads": "Roads",
}
MAX_NAME_LENGTH = 28
MAX_SEED = 999_999_999


class InvalidConfiguration(ValueError):
    """The settings contradict each other or are out of range."""


class MapGenerationError(RuntimeError):
    """Valid settings, but this seed leaves no room for something that was requested."""


_DEFAULTS = PRESETS[Environment.MIXED].values


@dataclass(frozen=True)
class MapConfig:
    name: str = ""  # empty = chosen automatically from the seed
    size: MapSize = MapSize.MEDIUM
    environment: Environment = Environment.MIXED
    origin: Origin = Origin.PRESET
    # The default map is the Mixed Woodland preset.
    forest_density: int = _DEFAULTS["forest_density"]
    dense_share: int = _DEFAULTS["dense_share"]
    rock_density: int = _DEFAULTS["rock_density"]
    bush_density: int = _DEFAULTS["bush_density"]
    villages: int = _DEFAULTS["villages"]
    rivers: int = _DEFAULTS["rivers"]
    roads: int = _DEFAULTS["roads"]

    def __post_init__(self):
        """Settings that differ from the preset are custom, no matter how they were created."""
        preset = PRESETS.get(self.environment)
        if self.origin is Origin.PRESET and preset and self.values != preset.values:
            object.__setattr__(self, "origin", Origin.CUSTOM)  # the dataclass is frozen

    @property
    def values(self) -> dict[str, int]:
        """The numeric settings that a preset defines."""
        return {field: getattr(self, field) for field in LIMITS}

    @property
    def environment_label(self) -> str:
        """For example "Dense Forest" or "Custom (Dense Forest)"."""
        name = self.environment.label
        return name if self.origin is Origin.PRESET else f"{self.origin.value} ({name})"

    def problems(self) -> list[str]:
        """Messages explaining everything that is wrong; empty when the settings are valid."""
        found = []
        if not isinstance(self.size, MapSize):
            found.append("Map size must be Small, Medium or Large.")
        if not isinstance(self.environment, Environment) or not isinstance(self.origin, Origin):
            found.append("The environment is unknown.")
        if len(self.name) > MAX_NAME_LENGTH:
            found.append(f"The scenario name can have at most {MAX_NAME_LENGTH} characters.")
        in_range = True
        for field, (low, high) in LIMITS.items():
            value = getattr(self, field)
            if type(value) is not int or not low <= value <= high:
                found.append(f"{LABELS[field]} must be a whole number from {low} to {high}.")
                in_range = False
        if in_range and self.forest_density + self.rock_density > 100:
            found.append(f"Forest ({self.forest_density}%) and rocks ({self.rock_density}%) need more than 100% "
                         "of the land. Lower one of them.")
        return found

    def validate(self) -> None:
        problems = self.problems()
        if problems:
            raise InvalidConfiguration(" ".join(problems))


def validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed <= MAX_SEED:
        raise InvalidConfiguration(f"The seed must be a whole number from 0 to {MAX_SEED}.")


def random_seed() -> int:
    return random.SystemRandom().randrange(100_000, 1_000_000)


def preset_config(environment: Environment, size: MapSize = MapSize.MEDIUM) -> MapConfig:
    return MapConfig(size=size, environment=environment, **PRESETS[environment].values)


def random_config() -> MapConfig:
    """Random size and environment, with random settings that are typical of that environment."""
    rng = random.SystemRandom()
    environment = rng.choice(list(Environment))
    values = {field: rng.randint(low, high) for field, (low, _, high) in PRESETS[environment].settings.items()}
    return MapConfig(size=rng.choice(list(MapSize)), environment=environment, origin=Origin.RANDOM, **values)
