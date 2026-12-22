"""Fixed checkpoints, matched controls and unseen-domain semantic edits."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from brizolite.metrics import winner
from brizolite.nano import BASE
from brizolite.semantic import quartets
from brizolite.v3 import NanoV3
from experiments.eval_v41 import datasets
from experiments.negation_v4 import evaluate_negation
from experiments.paired_v3 import paired_deltas
from experiments.v2 import SEEDS, metrics
from experiments.v3 import epoch
from experiments.v5 import BASELINE, OUT


def semantic_metrics(rows, predictions):
    scores = []
    for group in zip(*[iter(rows)]*4, strict=True):
        task = group[0]["template"]
        choices = [winner(predictions[r["id"]][task]) for r in group]
        hits = [choice == r["gold"][task] for r,choice in zip(group, choices)]
        scores.append(dict(changed_correct=hits[0] and hits[2], stable_correct=hits[1] and hits[3],
                           joint=all(hits), collateral=choices[1] != choices[3]))
    return {k:mean(s[k] for s in scores) for k in scores[0]}


@torch.no_grad()
def evaluate(kind, base, versions):
    reference = json.loads((BASELINE/"test.json").read_text())[kind]["final"]
    model = NanoV3(kind, base)
    results = {name:{seed:{} for seed in SEEDS} for name in versions}
    changes = {}
    fresh = [row for group in quartets(True) for row in group]
    for split, rows in [*datasets(), ("unseen", fresh)]:
        bank = model.prepare(rows)
        forecasts = {name:[] for name in versions}
        for seed in SEEDS:
            for name, folder in versions.items():
                model.restore(folder/f"{kind}-{seed}.safetensors")
                pred = epoch(model, bank)
                forecasts[name].append(pred)
                report = metrics(bank, pred)
                if split == "unseen":
                    report["edits"] = semantic_metrics(rows, pred)
                elif name == "v41":
                    saved = reference[str(seed)][split]
                    assert saved["tasks"] == report["tasks"]
                    assert saved.get("all") == report.get("all")
                results[name][seed][split] = report
        subsets = {split:rows}
        if split == "real":
            subsets.update({t:[r for r in rows if r["template"] == t] for t in ("banking","reviews")})
        for before in ("v41","nll"):
            for key, subset in subsets.items():
                changes.setdefault(before, {})[key] = paired_deltas(
                    subset, forecasts[before], forecasts["contrast"])
        print(kind, split, changes["v41"][split]["accuracy"])
    return results, changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    versions = {"v41":BASELINE, "nll":args.out/"nll", "contrast":args.out/"contrast"}
    results, changes = {}, {}
    for kind in ("reader","joint"):
        results[kind], changes[kind] = evaluate(kind, args.base, versions)
    for name, data in (("test",results),("changes",changes)):
        (args.out/f"{name}.json").write_text(json.dumps(data, indent=2)+"\n")
    negation = evaluate_negation(args.base, versions)
    previous = json.loads((BASELINE/"negation.json").read_text())
    for kind in negation:
        assert json.loads(json.dumps(negation[kind]["v41"])) == previous[kind]["final"]
    (args.out/"negation.json").write_text(json.dumps(negation,indent=2)+"\n")


if __name__ == "__main__":
    main()
