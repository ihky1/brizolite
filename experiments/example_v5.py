"""Probe the two refund phrasings from the v3 report, outside the benchmark."""
import argparse
import json

import torch

from brizolite.nano import BASE
from brizolite.v3 import NanoV3
from experiments.example_v3 import ask
from experiments.v2 import SEEDS
from experiments.v5 import BASELINE, OUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    qs = {"refund": ask("Does the author ask for a refund?"),
          "replace": ask("Does the author ask for a replacement?")}
    rows = ["No refund, please. Send me a replacement.",
            "Please do not refund me. Send me a replacement.",
            "Please do refund me. Send me a replacement."]
    results = {}
    for kind in ("reader", "joint"):
        model = NanoV3(kind, args.base)
        for version, folder in (("v41",BASELINE),("nll",OUT/"nll"),("contrast",OUT/"contrast")):
            for seed in SEEDS:
                model.restore(folder/f"{kind}-{seed}.safetensors")
                results[f"{version}-{kind}-{seed}"] = {
                    state: {k:p["true"] for k,p in model.predict(state, qs).items()}
                    for state in rows
                }
    (OUT/"example.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
