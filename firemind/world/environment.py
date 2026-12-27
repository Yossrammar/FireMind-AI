"""Environment presets: the single place where every environment is defined.

A preset has two parts:
    settings   values for the controls of the "New Map" dialog, written as
               (lowest, preset value, highest). Choosing the preset uses the middle
               value; "Random" picks any value between the two limits.
    growth     how the generator distributes the vegetation of this environment.

The colours of each environment are in `firemind/rendering/palettes.py`.
"""

from dataclasses import dataclass
from enum import Enum


class Environment(Enum):
    MIXED = "Mixed Woodland"
    MEDITERRANEAN = "Mediterranean Forest"
    DENSE = "Dense Forest"
    DRY = "Dry Grassland"
    ROCKY = "Rocky Woodland"
    RIVERSIDE = "Riverside Forest"
    RURAL = "Rural Settlement"

    @property
    def label(self) -> str:
        return self.value


@dataclass(frozen=True)
class Growth:
    """Natural distribution of plants. The defaults describe the Mixed Woodland."""
    cluster_size: float = 9.0    # size of forest patches, in cells
    moisture: float = 0.18       # how strongly trees prefer the river banks
    conifers: float = 0.0        # above 0: more conifers, below 0: more broadleaf trees
    spruce_share: float = 0.55   # share of spruces among conifers; the rest are pines
    broadleaf: tuple[float, float, float] = (0.5, 0.33, 0.17)  # oak, maple, birch
    river_width: float = 1.0


@dataclass(frozen=True)
class Preset:
    settings: dict[str, tuple[int, int, int]]
    growth: Growth = Growth()

    @property
    def values(self) -> dict[str, int]:
        return {field: value for field, (_, value, _) in self.settings.items()}


def _settings(forest, dense, rocks, bushes, villages, rivers, roads) -> dict[str, tuple[int, int, int]]:
    return {"forest_density": forest, "dense_share": dense, "rock_density": rocks, "bush_density": bushes,
            "villages": villages, "rivers": rivers, "roads": roads}


PRESETS: dict[Environment, Preset] = {
    Environment.MIXED: Preset(_settings(
        forest=(45, 65, 65), dense=(50, 62, 70), rocks=(2, 4, 8), bushes=(12, 20, 30),
        villages=(1, 1, 2), rivers=(1, 1, 2), roads=(1, 1, 2))),
    Environment.MEDITERRANEAN: Preset(_settings(
        forest=(50, 58, 70), dense=(30, 42, 55), rocks=(5, 8, 12), bushes=(25, 35, 45),
        villages=(1, 1, 2), rivers=(0, 1, 1), roads=(1, 2, 2)),
        Growth(cluster_size=6, conifers=-0.08, spruce_share=0.0, broadleaf=(0.45, 0.2, 0.35), river_width=0.8)),
    Environment.DENSE: Preset(_settings(
        forest=(80, 86, 90), dense=(75, 85, 95), rocks=(0, 2, 6), bushes=(25, 35, 45),
        villages=(0, 0, 1), rivers=(1, 1, 2), roads=(0, 1, 1)),
        Growth(cluster_size=13, conifers=0.12, broadleaf=(0.62, 0.3, 0.08))),
    Environment.DRY: Preset(_settings(
        forest=(10, 16, 25), dense=(10, 20, 35), rocks=(2, 5, 9), bushes=(8, 14, 22),
        villages=(0, 1, 1), rivers=(0, 1, 1), roads=(1, 1, 2)),
        Growth(cluster_size=4.5, moisture=0.3, conifers=-0.22, spruce_share=0.0, broadleaf=(0.45, 0.25, 0.3),
               river_width=0.62)),
    Environment.ROCKY: Preset(_settings(
        forest=(30, 40, 50), dense=(35, 48, 65), rocks=(15, 21, 28), bushes=(10, 18, 30),
        villages=(0, 1, 1), rivers=(0, 1, 2), roads=(0, 1, 2)),
        Growth(cluster_size=6.5, conifers=0.16, spruce_share=0.4, broadleaf=(0.45, 0.2, 0.35))),
    Environment.RIVERSIDE: Preset(_settings(
        forest=(55, 65, 75), dense=(50, 62, 75), rocks=(1, 3, 6), bushes=(25, 35, 45),
        villages=(0, 1, 2), rivers=(2, 2, 3), roads=(1, 1, 2)),
        Growth(cluster_size=9, moisture=0.5, conifers=-0.12, broadleaf=(0.45, 0.33, 0.22), river_width=1.12)),
    Environment.RURAL: Preset(_settings(
        forest=(25, 34, 45), dense=(35, 50, 65), rocks=(0, 2, 5), bushes=(8, 14, 22),
        villages=(2, 2, 3), rivers=(0, 1, 1), roads=(3, 3, 4)),
        Growth(cluster_size=6, conifers=-0.1, broadleaf=(0.42, 0.38, 0.2))),
}
