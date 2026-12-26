"""Same starting weights and exposures, but different rules."""
from pathlib import Path
from brizolite.logic61 import generate
from experiments.v6 import train

BASE = Path("checkpoints/nano-v6/composition")
OUT = Path("runs/v61")


if __name__=="__main__":
    train(lambda arm: generate(control=arm=="control"), BASE, OUT, ("logic","control"))
