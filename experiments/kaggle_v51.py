"""Build a local Kaggle input archive from an explicit allowlist. No uploads."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

FILES = (
    "LICENSE", "brizolite/*.py", "experiments/*.py", "data/nano/*.jsonl",
    "data/nano-v4/SOURCES.md", "runs/v4/train.jsonl", "runs/v4/real.jsonl",
    "checkpoints/nano-v41/*.safetensors", "checkpoints/nano-v5/*/*.safetensors",
    "checkpoints/nano-v5/test.json", "checkpoints/nano-v5/negation.json",
)


def main():
    path = Path("runs/nano51-input.zip")
    with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=2) as archive:
        for pattern in FILES:
            files = sorted(Path(".").glob(pattern))
            if not files:
                raise FileNotFoundError(pattern)
            for file in files:
                archive.write(file)
    print(path)


if __name__=="__main__":
    main()
