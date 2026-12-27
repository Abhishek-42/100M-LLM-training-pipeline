"""Create a Kaggle input containing only source and configuration."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    files = [root / name for name in ["requirements.txt", "README.md", "configs/model_config.yaml"]]
    files += list((root / "scripts").rglob("*.py"))
    with ZipFile(root / "rix-source.zip", "w", compression=ZIP_DEFLATED) as z:
        for file in sorted(files):
            z.write(file, file.relative_to(root))
    print(root / "rix-source.zip")
