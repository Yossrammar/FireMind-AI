"""Natural colours of every environment.

Colours are applied when the ground and the sprites are painted, never as a
filter over the finished picture. Shapes, light and shadows are the same
everywhere, and so are water, houses, roads and bridges.
"""

from dataclasses import dataclass, field, replace

from firemind.world.environment import Environment
from firemind.world.world_map import Species

Color = tuple[int, int, int]
Tones = tuple[Color, Color, Color]  # deepest shade, middle, brightest leaves


@dataclass(frozen=True)
class Palette:
    """The default values describe the Mixed Woodland."""
    # Ground
    grass_dark: Color = (92, 126, 62)
    grass_light: Color = (142, 164, 82)
    grass_dry: Color = (176, 172, 100)
    dry_amount: float = 0.55       # strength of the dry patches
    patch_size: float = 7.0        # size of light and dark meadow areas, in cells
    roughness: float = 1.0         # contrast of the fine ground texture
    bare: Color = (140, 136, 120)  # soil or stone that shows through the grass
    bare_amount: float = 0.0
    forest_floor: Color = (62, 84, 46)
    leaf_litter: Color = (98, 88, 54)
    gravel: Color = (140, 136, 120)
    dirt: Color = (178, 154, 110)
    # Plants
    canopy: dict[Species, Tones] = field(default_factory=lambda: {
        Species.OAK: ((26, 54, 30), (62, 104, 48), (122, 158, 74)),
        Species.MAPLE: ((36, 66, 30), (86, 128, 52), (156, 182, 84)),
        Species.BIRCH: ((58, 78, 34), (124, 146, 62), (190, 200, 106)),
        Species.PINE: ((16, 44, 36), (36, 84, 62), (88, 134, 94)),
        Species.SPRUCE: ((18, 44, 40), (44, 88, 76), (104, 146, 122)),
    })
    bushes: tuple[Tones, Tones, Tones, Tones] = (
        ((44, 70, 32), (98, 128, 52), (164, 180, 88)), ((36, 66, 38), (78, 118, 60), (138, 166, 88)),
        ((58, 76, 34), (120, 136, 58), (182, 188, 98)), ((40, 68, 42), (88, 120, 68), (150, 170, 100)))
    berries: Color = (206, 74, 66)
    tufts: tuple[Color, Color] = ((58, 92, 40), (164, 180, 92))
    tuft_density: float = 1.0
    flowers: tuple[Color, Color, Color, Color] = (
        (244, 240, 226), (240, 206, 98), (206, 150, 200), (232, 142, 118))
    flower_chance: float = 0.10
    # Rocks: every stone has a colour between these two
    rocks: tuple[Color, Color] = ((126, 128, 126), (150, 142, 128))
    moss: Color = (112, 128, 80)


def _trees(oak: Tones, maple: Tones, birch: Tones, pine: Tones, spruce: Tones) -> dict[Species, Tones]:
    return dict(zip(Species, (oak, maple, birch, pine, spruce)))


MIXED = Palette()

PALETTES: dict[Environment, Palette] = {
    Environment.MIXED: MIXED,
    Environment.MEDITERRANEAN: replace(  # olive trees, warm grass, pale limestone, lavender
        MIXED,
        grass_dark=(136, 138, 78), grass_light=(180, 170, 104), grass_dry=(206, 186, 124), patch_size=5.0,
        roughness=1.25, bare=(196, 166, 122), bare_amount=0.35, forest_floor=(100, 96, 62),
        leaf_litter=(138, 116, 74), gravel=(180, 168, 140), dirt=(200, 166, 120),
        canopy=_trees(((42, 52, 32), (88, 102, 60), (146, 156, 100)), ((50, 58, 32), (106, 114, 62), (164, 168, 102)),
                      ((60, 70, 50), (122, 134, 96), (180, 188, 144)), ((30, 50, 30), (64, 94, 52), (114, 140, 84)),
                      ((30, 50, 34), (62, 92, 60), (112, 138, 92))),
        bushes=(((52, 62, 36), (108, 118, 66), (164, 170, 108)), ((60, 68, 46), (120, 130, 88), (174, 182, 132)),
                ((58, 62, 52), (112, 120, 88), (164, 170, 130)), ((48, 62, 34), (98, 114, 58), (152, 162, 96))),
        berries=(150, 118, 182), tufts=((106, 112, 56), (208, 194, 120)),
        flowers=((244, 236, 214), (240, 204, 92), (160, 130, 192), (214, 84, 62)), flower_chance=0.12,
        rocks=((180, 172, 154), (202, 190, 166)), moss=(146, 142, 92)),
    Environment.DENSE: replace(  # deep greens and dark, mossy ground
        MIXED,
        grass_dark=(64, 100, 52), grass_light=(100, 134, 66), grass_dry=(124, 138, 76), dry_amount=0.3,
        patch_size=5.0, forest_floor=(42, 62, 38), leaf_litter=(74, 68, 44), gravel=(112, 114, 102),
        dirt=(146, 124, 88),
        canopy=_trees(((16, 40, 26), (40, 82, 42), (90, 132, 64)), ((22, 48, 28), (56, 100, 46), (114, 150, 74)),
                      ((36, 62, 32), (84, 120, 56), (142, 168, 88)), ((10, 34, 30), (26, 68, 52), (66, 112, 80)),
                      ((12, 34, 34), (30, 70, 62), (78, 122, 104))),
        bushes=(((24, 50, 28), (62, 98, 46), (118, 146, 76)), ((22, 48, 32), (54, 92, 52), (104, 138, 78)),
                ((36, 58, 30), (84, 110, 50), (138, 156, 82)), ((26, 52, 36), (62, 98, 60), (116, 146, 90))),
        tufts=((38, 72, 34), (122, 150, 76)), flower_chance=0.05,
        rocks=((102, 110, 102), (120, 120, 106)), moss=(84, 112, 62)),
    Environment.DRY: replace(  # golden grass, ochre leaves, sandstone
        MIXED,
        grass_dark=(170, 150, 90), grass_light=(204, 182, 114), grass_dry=(222, 202, 136), patch_size=8.0,
        roughness=1.35, bare=(176, 142, 96), bare_amount=0.45, forest_floor=(140, 122, 72),
        leaf_litter=(150, 116, 68), gravel=(172, 150, 118), dirt=(168, 134, 90),
        canopy=_trees(((58, 62, 34), (114, 114, 60), (168, 162, 94)), ((86, 72, 36), (150, 124, 60), (200, 172, 94)),
                      ((94, 84, 42), (164, 146, 74), (212, 194, 118)), ((42, 56, 36), (84, 102, 60), (132, 146, 90)),
                      ((42, 56, 40), (82, 100, 66), (130, 144, 98))),
        bushes=(((76, 74, 38), (136, 128, 66), (188, 176, 106)), ((90, 78, 40), (150, 130, 70), (200, 180, 112)),
                ((70, 74, 42), (126, 126, 72), (180, 174, 112)), ((82, 72, 38), (142, 124, 64), (192, 172, 102))),
        berries=(190, 96, 58), tufts=((142, 118, 56), (234, 212, 142)), tuft_density=1.6,
        flowers=((244, 234, 206), (236, 198, 92), (214, 176, 120), (222, 142, 88)), flower_chance=0.04,
        rocks=((168, 144, 114), (186, 164, 132)), moss=(150, 130, 84)),
    Environment.ROCKY: replace(  # muted greens, bare stone, cool grey rocks
        MIXED,
        grass_dark=(102, 114, 82), grass_light=(138, 144, 104), grass_dry=(160, 154, 120), patch_size=4.5,
        roughness=1.6, bare=(142, 140, 130), bare_amount=0.55, forest_floor=(78, 84, 62),
        leaf_litter=(104, 96, 72), gravel=(136, 136, 130), dirt=(160, 146, 118),
        canopy=_trees(((34, 50, 36), (74, 96, 64), (122, 138, 94)), ((44, 56, 40), (94, 110, 72), (144, 154, 106)),
                      ((70, 78, 52), (126, 134, 90), (174, 180, 130)), ((26, 44, 40), (54, 82, 68), (100, 128, 106)),
                      ((26, 44, 46), (54, 80, 78), (104, 132, 124))),
        bushes=(((52, 62, 40), (102, 112, 70), (152, 158, 108)), ((46, 60, 44), (88, 106, 74), (136, 150, 106)),
                ((62, 66, 42), (116, 118, 72), (164, 162, 108)), ((48, 62, 48), (94, 108, 80), (142, 152, 116))),
        berries=(178, 84, 74), tufts=((78, 92, 58), (166, 168, 118)), tuft_density=0.8, flower_chance=0.05,
        rocks=((122, 128, 134), (148, 148, 146)), moss=(116, 126, 92)),
    Environment.RIVERSIDE: replace(  # fresh, moist greens with many flowers
        MIXED,
        grass_dark=(80, 122, 66), grass_light=(124, 160, 84), grass_dry=(152, 176, 98), dry_amount=0.35,
        forest_floor=(54, 82, 48), leaf_litter=(84, 84, 52), gravel=(134, 136, 122), dirt=(164, 142, 102),
        canopy=_trees(((22, 56, 32), (56, 112, 54), (114, 166, 82)), ((32, 70, 34), (78, 136, 58), (144, 188, 92)),
                      ((52, 82, 38), (114, 152, 68), (176, 204, 112)), ((16, 48, 38), (38, 92, 66), (92, 142, 98)),
                      ((18, 48, 42), (44, 96, 80), (104, 152, 126))),
        bushes=(((36, 72, 34), (84, 134, 58), (148, 184, 92)), ((30, 68, 40), (68, 122, 64), (126, 170, 94)),
                ((50, 78, 36), (108, 142, 62), (168, 192, 102)), ((34, 70, 46), (78, 126, 74), (138, 176, 106))),
        tufts=((46, 94, 42), (150, 184, 96)), tuft_density=1.2, flower_chance=0.16,
        rocks=((120, 126, 124), (140, 138, 128)), moss=(96, 128, 74)),
    Environment.RURAL: replace(  # light pastures with flowers and worn soil
        MIXED,
        grass_dark=(118, 142, 72), grass_light=(166, 176, 94), grass_dry=(194, 184, 112), dry_amount=0.7,
        patch_size=10.0, roughness=0.85, bare=(184, 160, 116), bare_amount=0.2, forest_floor=(82, 96, 54),
        leaf_litter=(116, 100, 62), dirt=(190, 162, 116),
        canopy=_trees(((34, 58, 32), (76, 112, 52), (136, 162, 82)), ((56, 72, 32), (114, 132, 56), (174, 182, 92)),
                      ((70, 82, 38), (138, 150, 68), (198, 200, 112)), ((24, 50, 38), (50, 92, 64), (102, 142, 98)),
                      ((26, 50, 42), (54, 94, 78), (112, 150, 122))),
        tufts=((86, 112, 50), (188, 192, 108)), flower_chance=0.18),
}
