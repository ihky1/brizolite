"""Evaluate checkpoint selection and epoch six against both 936-step baselines."""
import argparse
import json
from pathlib import Path

import torch

from brizolite.criteria import paired
from brizolite.nano import BASE
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.negation_v4 import evaluate_negation
from experiments.paired_v3 import paired_deltas
from experiments.v2 import SEEDS, metrics
from experiments.v3 import epoch
from experiments.v4 import read


def datasets():
    for split in ("control", "reword", "transfer"):
        yield split, list(paired(split))
    yield "legacy", load("test")
    yield "real", read("real")


@torch.no_grad()
def evaluate(kind, base, versions):
    model = NanoV3(kind, base)
    reference = json.loads((versions["v4"]/"test.json").read_text())[kind]
    results = {name: {seed: {} for seed in SEEDS} for name in versions}
    changes = {}
    for split, rows in datasets():
        bank = model.prepare(rows)
        forecasts = {name: [] for name in versions}
        for seed in SEEDS:
            cache = {}
            for name, folder in versions.items():
                path = folder / f"{kind}-{seed}.safetensors"
                # Some seeds select epoch six. Compute each distinct prediction once.
                weights = path.read_bytes()
                if weights not in cache:
                    cache[weights] = epoch(model.restore(path), bank)
                pred = cache[weights]
                forecasts[name].append(pred)
                results[name][seed][split] = metrics(bank, pred)
            old = results["v4"][seed][split]
            expected = reference[str(seed)][split]
            assert old["tasks"] == expected["tasks"] and old.get("all") == expected.get("all")
        subsets = {split: rows}
        if split == "real":
            subsets.update({t:[r for r in rows if r["template"] == t] for t in ("banking","reviews")})
        for before in ("v4", "replay"):
            for after in ("selected", "final"):
                table = changes.setdefault(f"{before}-{after}", {})
                for key, subset in subsets.items():
                    table[key] = paired_deltas(subset, forecasts[before], forecasts[after])
        print(kind, split, changes["replay-final"][split]["accuracy"])
    return results, changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v41"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    baseline = Path("checkpoints/nano-v4")
    versions = {"v4":baseline, "replay":args.out/"replay", "selected":args.out, "final":args.out/"final"}
    results, changes = {}, {}
    for kind in ("reader", "joint"):
        results[kind], changes[kind] = evaluate(kind, args.base, versions)
    for name, data in (("test", results), ("changes", changes)):
        (args.out/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")
    negation = evaluate_negation(args.base, versions)
    previous = json.loads((baseline/"negation.json").read_text())
    for kind in negation:
        assert json.loads(json.dumps(negation[kind]["v4"])) == previous[kind]["v4"]
    (args.out/"negation.json").write_text(json.dumps(negation,indent=2)+"\n")


if __name__ == "__main__":
    main()
