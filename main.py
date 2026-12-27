"""Start FireMind AI:  python main.py [--seed NUMBER]"""

import argparse

from firemind.app import App
from firemind.world.map_config import MAX_SEED


def _seed(text: str) -> int:
    value = int(text)
    if not 0 <= value <= MAX_SEED:
        raise argparse.ArgumentTypeError(f"the seed must be between 0 and {MAX_SEED}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="FireMind AI wildfire simulation")
    parser.add_argument("--seed", type=_seed, help="open a specific map instead of a random one")
    App(parser.parse_args().seed).run()


if __name__ == "__main__":
    main()
