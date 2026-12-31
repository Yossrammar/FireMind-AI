"""Central configuration. Change visual or behavioural constants here, not in the code."""

from pathlib import Path

APP_NAME = "FireMind AI"

# --- World -----------------------------------------------------------------
MAP_COLS = 60
MAP_ROWS = 40

# --- Simulation --------------------------------------------------------------
SIMULATION_SPEEDS = (0.25, 0.5, 1, 2, 4, 8)  # multiples of the normal number of ticks per second

# --- Window ----------------------------------------------------------------
TARGET_FPS = 60
MIN_WINDOW = (1120, 700)
PREFERRED_WINDOW = (1600, 900)
SCREEN_FRACTION = 0.88  # default window never exceeds this share of the desktop

# --- Camera ----------------------------------------------------------------
BASE_CELL_PX = 24        # 100 % zoom means one cell is 24 screen pixels
MAX_CELL_PX = 96         # 400 %
ZOOM_STEP = 1.2          # one wheel notch or one click on +/-
CAMERA_EASING = 14.0     # higher = snappier zoom animation
FIT_PADDING = 12         # empty pixels kept around the map by "Fit map"
KEY_PAN_SPEED = 900      # pixels per second with the arrow keys

# --- Scenarios -------------------------------------------------------------
SCENARIO_FOLDER = Path(__file__).parent.parent / "scenarios"  # saved maps; created when the first one is saved

# --- Rendering -------------------------------------------------------------
WORLD_CELL_PX = 64       # resolution of the cached world image
GROUND_CELL_PX = 32      # resolution of the numpy-painted ground (then upscaled)

# --- Fire overlay ------------------------------------------------------------
FIRE_COLORS = {
    "hot": (255, 214, 92),
    "flame": (236, 82, 24),
    "ember": (176, 62, 38),
}

# --- Palette ---------------------------------------------------------------
BACKGROUND = (11, 20, 24)        # 0B1418
SECONDARY = (17, 31, 37)         # 111F25
PANEL = (23, 42, 48)             # 172A30
PANEL_HOVER = (31, 55, 62)
BORDER = (36, 61, 69)
PRIMARY = (41, 211, 162)         # 29D3A2
FIRE = (255, 112, 52)            # FF7034
WARNING = (255, 181, 71)         # FFB547
PROTECTED = (226, 74, 66)        # E24A42, cells that the editor must not change
CRITICAL = (240, 68, 82)         # F04452
TEXT = (241, 245, 249)           # F1F5F9
MUTED = (168, 184, 194)          # A8B8C2, slightly lighter than the original 94A7B3 for readability
