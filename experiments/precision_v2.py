"""Recheck the FP32 structural probe in higher precision without changing weights."""
import argparse
from pathlib import Path
import json

import torch
from safetensors.torch import load_file

from brizolite.data import questions
from brizolite.nano import BASE
from brizolite.v2 import Variant
from experiments.check_v2 import close
from experiments.v2 import HEADS, SEEDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = "The package arrived yesterday but my card was charged twice. Please refund me today."
    results = {}
    for kind in HEADS:
        model = Variant(kind, args.base).eval().double()
        stats = dict(max_delta=0., above_tolerance=0, flips=0)
        for seed in SEEDS:
            model.reader.load_state_dict(load_file(args.out/f"{kind}-{seed}.safetensors"))
            qs = questions()
            ref = model.predict(state, qs)
            for k, q in qs.items():
                swapped = dict(q, criteria=dict(reversed(q["criteria"].items())))
                close({k:ref[k]}, model.predict(state, {k:swapped}), stats)
        print(kind, stats)
        assert not stats["above_tolerance"] and not stats["flips"]
        results[kind] = stats
    (args.out/"precision.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
