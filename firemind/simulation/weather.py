"""Weather: wind, temperature and humidity, and how strongly they change the spread of fire.

These are simple educational approximations, not a scientific wildfire forecast. Every influence is one factor
that multiplies the chance of a cell to catch fire. In "Normal" weather all factors are 1.
"""

import math
from dataclasses import dataclass
from enum import Enum

# Allowed (minimum, maximum) values.
WIND_SPEED_LIMITS = 0, 60       # km/h
TEMPERATURE_LIMITS = -10, 50    # degrees Celsius
HUMIDITY_LIMITS = 0, 100        # percent

NORMAL_TEMPERATURE = 20
NORMAL_HUMIDITY = 40
TEMPERATURE_EFFECT = 0.03       # +10 degrees make ignition about 1.35 times as likely
HUMIDITY_EFFECT = 0.02          # +10 percent humidity make it about 0.82 times as likely
WIND_EFFECT = 1 / 40            # at 40 km/h: 2.7 times as likely with the wind, 0.37 times against it


class WindDirection(Enum):
    """The direction the wind comes FROM, as in weather reports. `vector` says where the air moves:
    x to the right (east), y down (south)."""
    CALM = ("Calm", 0, 0)
    N = ("north", 0, 1)
    NE = ("north-east", -1, 1)
    E = ("east", -1, 0)
    SE = ("south-east", -1, -1)
    S = ("south", 0, -1)
    SW = ("south-west", 1, -1)
    W = ("west", 1, 0)
    NW = ("north-west", 1, 1)

    def __init__(self, label: str, dx: int, dy: int):
        self.label = label
        length = math.hypot(dx, dy) or 1.0
        self.vector = dx / length, dy / length


@dataclass(frozen=True)
class Weather:
    wind: WindDirection = WindDirection.CALM
    wind_speed: int = 0
    temperature: int = NORMAL_TEMPERATURE
    humidity: int = NORMAL_HUMIDITY

    def __post_init__(self):
        if not isinstance(self.wind, WindDirection):
            raise ValueError("wind must be a WindDirection")
        for name, (low, high) in (("wind_speed", WIND_SPEED_LIMITS), ("temperature", TEMPERATURE_LIMITS),
                                  ("humidity", HUMIDITY_LIMITS)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be a whole number from {low} to {high}")

    @property
    def is_calm(self) -> bool:
        return self.wind is WindDirection.CALM or self.wind_speed == 0

    @property
    def wind_vector(self) -> tuple[float, float]:
        """Movement of the air (x to the east, y to the south) in km/h."""
        x, y = self.wind.vector
        return x * self.wind_speed, y * self.wind_speed

    @property
    def ignition_factor(self) -> float:
        """Influence of temperature and humidity: hot and dry air makes ignition more likely."""
        return math.exp(TEMPERATURE_EFFECT * (self.temperature - NORMAL_TEMPERATURE)
                        - HUMIDITY_EFFECT * (self.humidity - NORMAL_HUMIDITY))

    def wind_factor(self, dx: float, dy: float) -> float:
        """Influence of the wind on fire that spreads in the direction (dx, dy): above 1 with the wind,
        below 1 against it, 1 at a right angle to it."""
        if self.is_calm:
            return 1.0
        x, y = self.wind.vector
        cosine = (x * dx + y * dy) / math.hypot(dx, dy)
        return math.exp(WIND_EFFECT * self.wind_speed * cosine)

    @property
    def summary(self) -> str:
        wind = "calm" if self.is_calm else f"{self.wind.name} {self.wind_speed} km/h"
        return f"{self.temperature} °C, {self.humidity}%, {wind}"


NORMAL = Weather()
WEATHER_PRESETS: dict[str, Weather] = {
    "Normal": NORMAL,
    "Hot and dry": Weather(WindDirection.S, 10, 34, 25),
    "Windy": Weather(WindDirection.W, 45, 22, 30),
    "Humid": Weather(WindDirection.SW, 10, 16, 85),
    "Extreme": Weather(WindDirection.W, 45, 45, 5),
}


def preset_name(weather: Weather) -> str:
    """Name of the preset with exactly these values, otherwise "Custom"."""
    return next((name for name, preset in WEATHER_PRESETS.items() if preset == weather), "Custom")
