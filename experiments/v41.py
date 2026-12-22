"""Train Reader and Joint for six complete epochs of the unchanged Nano v4 dataset."""
import argparse
from hashlib import sha256
from pathlib import Path

import torch

from brizolite.corpus_v4 import ROOT
from brizolite.nano import BASE
from experiments.v4 import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v41"))
    args = parser.parse_args()
    digest = sha256((ROOT/"train.jsonl").read_bytes()).hexdigest()
    if digest != "af06939f62d52b28de70e066362198a3a57692aa21aca62fe84d1d8be26b57f6":
        raise ValueError("Rebuild the original v4 corpus first")
    (args.out/"final").mkdir(exist_ok=True, parents=True)
    (args.out/"replay").mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    results = {}
    for kind in ("reader", "joint"):
        train(kind, args, results, extended=True)


if __name__ == "__main__":
    main()
