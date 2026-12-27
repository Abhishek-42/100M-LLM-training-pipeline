import argparse
import json
from pathlib import Path

from rix.core import DEFAULT_CONFIG, ROOT, read_config
from rix.data import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare the TinyStories training cache")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--cache", type=Path, default=ROOT / "data/tokenized/tinystories")
    p.add_argument("--samples", type=int, help="Limit training stories for a pilot")
    args = p.parse_args()
    if args.samples is not None and args.samples < 1:
        p.error("--samples must be positive")
    meta = prepare(read_config(args.config), args.cache, args.samples)
    print(json.dumps(meta, indent=2))
