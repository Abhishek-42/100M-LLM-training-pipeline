import argparse
from pathlib import Path

from rix.storage import package

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Package an existing final model for laptop inference")
    p.add_argument("folder", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    dest = args.zip or Path(args.folder.name + ".zip")
    package(args.folder, dest)
    print(dest.resolve())
