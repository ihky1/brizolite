"""Inspect a README error on two phrasings. Excluded from all benchmarks."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from brizolite.nano import BASE
from brizolite.v3 import NanoV3
from experiments.v2 import SEEDS


def ask(text):
    return dict(type="noul", instructions=text, criteria={"true":"Yes", "false":"No"},
                open_set=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    qs = {"refund": ask("Does the author ask for a refund?"),
          "replace": ask("Does the author ask for a replacement?")}
    rows = ["No refund, please. Send me a replacement.",
            "Please do not refund me. Send me a replacement."]
    results = {}
    for kind in ("reader", "joint"):
        for version in ("v2", "v3"):
            model = NanoV3(kind, args.base)
            for seed in SEEDS:
                name = f"{kind}-{seed}.safetensors"
                if version == "v2":
                    model.reader.load_state_dict(load_file(Path("checkpoints/nano-v2") / name))
                else:
                    model.restore(args.out/name)
                results[f"{version}-{kind}-{seed}"] = {
                    state: {k:p["true"] for k,p in model.predict(state, qs).items()}
                    for state in rows
                }
    (args.out/"example.json").write_text(json.dumps(results,indent=2)+"\n")
    for run, predictions in results.items():
        print(run, [[round(p,4) for p in row.values()] for row in predictions.values()])


if __name__ == "__main__":
    main()
