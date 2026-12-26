"""Report all arms on the same tests with fixed checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from brizolite.semantic51 import diverse, embedded, quartets
from brizolite.corpus_v4 import norm
from brizolite.v3 import NanoV3
from experiments.eval_v41 import datasets
from experiments.eval_v5 import semantic_metrics
from experiments.negation_v4 import evaluate_negation
from experiments.paired_v3 import paired_deltas
from experiments.v2 import metrics
from experiments.v3 import epoch
from experiments.v51 import ARMS, BASE, OUT, SEEDS

V5 = Path("checkpoints/nano-v5")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    versions = {"v5":V5/"contrast", "old_nll":V5/"nll", **{arm:OUT/arm for arm in ARMS}}
    reference = json.loads((V5/"test.json").read_text())
    splits = dict(datasets())
    splits["unseen"] = [r for g in quartets(True) for r in g]
    splits["embedded"] = [r for g in embedded() for r in g]
    splits["plain"] = [r for g in embedded(False) for r in g]
    held = {norm(r["state"]) for r in splits["embedded"]}
    assert held.isdisjoint(norm(r["state"]) for g in diverse() for r in g)
    results, changes = {}, {}
    for kind in ("reader","joint"):
        model = NanoV3(kind,args.base)
        results[kind] = {arm:{seed:{} for seed in SEEDS} for arm in versions}
        changes[kind] = {}
        for split, rows in splits.items():
            bank = model.prepare(rows)
            forecasts = {arm:[] for arm in versions}
            for arm, folder in versions.items():
                for seed in SEEDS:
                    model.restore(folder/f"{kind}-{seed}.safetensors")
                    pred = epoch(model, bank)
                    forecasts[arm].append(pred)
                    report = metrics(bank, pred)
                    if split in ("unseen","embedded","plain"):
                        report["edits"] = semantic_metrics(rows,pred)
                    if arm in ("v5","old_nll") and split not in ("embedded","plain"):
                        prev = "contrast" if arm=="v5" else "nll"
                        assert reference[kind][prev][str(seed)][split]["tasks"] == report["tasks"]
                    results[kind][arm][seed][split] = report
            if split in ("transfer","reword","unseen","embedded"):
                for before, after in [("old_nll","nll"),("change","both"),("stable","both"),
                                      *((a,b) for a in ("v5","nll") for b in ARMS if a!=b)]:
                    changes[kind].setdefault(f"{before}-{after}",{})[split] = paired_deltas(
                        rows, forecasts[before], forecasts[after])
            print(kind,split,flush=True)
    for name,value in (("test",results),("changes",changes)):
        (OUT/f"{name}.json").write_text(json.dumps(value,indent=2)+"\n")
    negation = evaluate_negation(args.base,versions)
    old = json.loads((V5/"negation.json").read_text())
    for kind in negation:
        assert json.loads(json.dumps(negation[kind]["v5"])) == old[kind]["contrast"]
    (OUT/"negation.json").write_text(json.dumps(negation,indent=2)+"\n")


if __name__=="__main__":
    main()
