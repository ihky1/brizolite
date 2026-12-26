"""Frozen cross-domain comparison. Bootstrap all 32 answers per scenario together."""
import json
import torch

from brizolite.logic61 import generate
from experiments.eval_v6 import (NanoV3, LOGIC, SEEDS, datasets, epoch, generate as lights,
                                 composition_metrics, metrics, paired_deltas, winner)
from experiments.nli61 import summarize
from experiments.v61 import BASE, OUT

VERSIONS = {"v6":BASE,"control":OUT/"control","v61":OUT/"logic"}


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    reference = json.loads((BASE.parent/"test.json").read_text())
    splits = {s:list(generate(s)) for s in ("seen","transfer","alternate")}
    splits["domains"] = splits.pop("transfer")
    splits.update({s:list(lights(s)) for s in ("pairs","nested","rooms")})
    splits.update(datasets())
    results, changes = {}, {}
    for kind in ("reader","joint"):
        model = NanoV3(kind,".ettin")
        results[kind] = {arm:{seed:{} for seed in SEEDS} for arm in VERSIONS}
        changes[kind] = {}
        for split,rows in splits.items():
            bank = model.prepare(rows)
            predictions = {arm:[] for arm in VERSIONS}
            for arm,folder in VERSIONS.items():
                for seed in SEEDS:
                    model.restore(folder/f"{kind}-{seed}.safetensors")
                    pred = epoch(model,bank)
                    predictions[arm].append(pred)
                    if split in ("seen","domains","alternate"):
                        report = summarize(rows,[winner(pred[r["id"]]["logic"])=="true" for r in rows])
                    elif split in LOGIC:
                        report = composition_metrics(rows,pred)
                        if arm=="v6":
                            assert report==reference[kind]["v6"][str(seed)][split]
                    else:
                        report = metrics(bank,pred)
                        if arm=="v6":
                            assert report["tasks"]==reference[kind]["v6"][str(seed)][split]["tasks"]
                    results[kind][arm][seed][split] = report
            if split in ("seen","domains","alternate","transfer","reword"):
                subset = rows if split in ("transfer","reword") else [
                    dict(r,source=r["source"].rsplit("-",1)[0]) for r in rows]
                changes[kind][split] = {arm:paired_deltas(subset,predictions[arm],predictions["v61"])
                                        for arm in ("v6","control")}
            print(kind,split,flush=True)
            (OUT/"test.json").write_text(json.dumps(results,indent=2)+"\n")
    (OUT/"changes.json").write_text(json.dumps(changes,indent=2)+"\n")


if __name__=="__main__":
    main()
