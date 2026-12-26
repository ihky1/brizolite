"""Fixed evaluation on held-out compositions and unchanged legacy benchmarks."""
import json
from statistics import mean
import torch

from brizolite.composition import generate
from brizolite.metrics import winner
from brizolite.semantic import quartets
from experiments.eval_v41 import datasets
from experiments.eval_v5 import semantic_metrics
from experiments.negation_v4 import evaluate_negation
from experiments.paired_v3 import paired_deltas
from experiments.v2 import metrics
from experiments.v3 import epoch
from experiments.v6 import SEEDS, OUT, BASELINE, NanoV3

VERSIONS = {"v51":BASELINE,"atomic":OUT/"atomic","v6":OUT/"composition"}
LOGIC = ("pairs","wording","rooms","nested")


def composition_metrics(rows, pred):
    scores = []
    for group in zip(*[iter(rows)]*4,strict=True):
        hits = [winner(pred[r["id"]]["logic"]) == r["gold"]["logic"] for r in group]
        scores.append(dict(atomic=mean(hits[:2]), compound=mean(hits[2:]),
                           both=all(hits[2:]), complete=all(hits)))
    return {key:mean(s[key] for s in scores) for key in scores[0]}


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    reference = json.loads((BASELINE.parent/"test.json").read_text())
    splits = {key:list(generate(key)) for key in LOGIC}
    splits.update(datasets())
    splits["unseen"] = [row for group in quartets(True) for row in group]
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
                    if split in LOGIC:
                        report = composition_metrics(rows,pred)
                    else:
                        report = metrics(bank,pred)
                        if split=="unseen":
                            report["edits"] = semantic_metrics(rows,pred)
                        if arm=="v51":
                            assert report["tasks"]==reference[kind]["both"][str(seed)][split]["tasks"]
                    results[kind][arm][seed][split] = report
            if split in (*LOGIC,"transfer","reword"):
                subset = [r for i,r in enumerate(rows) if split not in LOGIC or i%4>=2]
                changes[kind][split] = {arm:paired_deltas(subset,predictions[arm],predictions["v6"])
                                        for arm in ("v51","atomic")}
            print(kind,split,flush=True)
            (OUT/"test.json").write_text(json.dumps(results,indent=2)+"\n")
    (OUT/"changes.json").write_text(json.dumps(changes,indent=2)+"\n")
    negation = evaluate_negation(".ettin",VERSIONS)
    old = json.loads((BASELINE.parent/"negation.json").read_text())
    for kind in negation:
        assert json.loads(json.dumps(negation[kind]["v51"]))==old[kind]["both"]
    (OUT/"negation.json").write_text(json.dumps(negation,indent=2)+"\n")


if __name__=="__main__":
    main()
