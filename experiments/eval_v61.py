"""Frozen cross-domain comparison. Bootstrap all 32 answers per scenario together."""
import json
import numpy as np
import torch

from brizolite.logic61 import generate
from experiments.eval_v6 import (NanoV3, LOGIC, SEEDS, datasets, epoch, generate as lights,
                                 composition_metrics, metrics, paired_deltas, winner)
from experiments.nli61 import summarize
from experiments.v61 import BASE, OUT

VERSIONS = {"v6":BASE,"control":OUT/"control","v61":OUT/"logic"}


def table_delta(rows, before, after):
    # Average the eight full-table outcomes and fixed seeds within each scenario.
    def scores(runs):
        hits = np.array([[winner(pred[r["id"]]["logic"])==r["gold"]["logic"] for r in rows]
                         for pred in runs])
        return hits.reshape(len(runs),-1,4,8).all(axis=2).mean(axis=(0,2))

    delta = scores(after)-scores(before)
    samples = np.random.default_rng(17).choice(delta,(5000,len(delta))).mean(1)
    return dict(sources=len(delta), delta=float(delta.mean()), ci95=np.quantile(samples,[.025,.975]).tolist())


@torch.no_grad()
def evaluate(versions, base, out, baseline, target, extra=False):
    torch.set_num_threads(4)
    reference = json.loads((base.parent/"test.json").read_text())
    splits = {s:list(generate(s)) for s in ("seen","transfer","alternate")}
    splits["domains"] = splits.pop("transfer")
    splits.update({s:list(lights(s)) for s in ("pairs","nested","rooms")})
    splits.update(datasets())
    if extra:
        from brizolite.semantic import quartets
        from experiments.eval_v5 import semantic_metrics
        splits["unseen"] = [r for g in quartets(True) for r in g]
    results, changes = {}, {}
    for kind in ("reader","joint"):
        model = NanoV3(kind,".ettin")
        results[kind] = {arm:{seed:{} for seed in SEEDS} for arm in versions}
        changes[kind] = {}
        for split,rows in splits.items():
            bank = model.prepare(rows)
            predictions = {arm:[] for arm in versions}
            for arm,folder in versions.items():
                for seed in SEEDS:
                    model.restore(folder/f"{kind}-{seed}.safetensors")
                    pred = epoch(model,bank)
                    predictions[arm].append(pred)
                    if split in ("seen","domains","alternate"):
                        report = summarize(rows,[winner(pred[r["id"]]["logic"])=="true" for r in rows])
                        if extra and arm==baseline:
                            assert report==reference[kind][baseline][str(seed)][split]
                    elif split in LOGIC:
                        report = composition_metrics(rows,pred)
                        if arm==baseline:
                            assert report==reference[kind][baseline][str(seed)][split]
                    else:
                        report = metrics(bank,pred)
                        if split=="unseen":
                            report["edits"] = semantic_metrics(rows,pred)
                        elif arm==baseline:
                            assert report["tasks"]==reference[kind][baseline][str(seed)][split]["tasks"]
                    results[kind][arm][seed][split] = report
            if split in ("seen","domains","alternate","transfer","reword"):
                subset = rows if split in ("transfer","reword") else [
                    dict(r,source=r["source"].rsplit("-",1)[0]) for r in rows]
                changes[kind][split] = {arm:paired_deltas(subset,predictions[arm],predictions[target])
                                        for arm in versions if arm!=target}
                if extra and split in ("seen","domains","alternate"):
                    for arm,change in changes[kind][split].items():
                        change["tables"] = table_delta(rows,predictions[arm],predictions[target])
            print(kind,split,flush=True)
            (out/"test.json").write_text(json.dumps(results,indent=2)+"\n")
    (out/"changes.json").write_text(json.dumps(changes,indent=2)+"\n")


if __name__=="__main__":
    evaluate(VERSIONS, BASE, OUT, "v6", "v61")
