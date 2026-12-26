"""Exploratory retention run from the same v6.4 starts."""
from pathlib import Path
from experiments.v65 import main

if __name__=="__main__":
    main(("retain",),Path("runs/v65r"))
