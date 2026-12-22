"""Held-out paired text edits. Two simultaneous questions, one expected change."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from brizolite.corpus import ITEMS, NAMES
from brizolite.corpus_v4 import ROOT, norm
from brizolite.criteria import RULES
from brizolite.nano import BASE
from brizolite.v3 import NanoV3
from experiments.example_v3 import ask
from experiments.v2 import SEEDS
from experiments.v4 import read

# The first two strings differ only by a negator. The third is an unchanged fact.
PROBES = {
    "refund": [
        ("I do want my money back.", "I do not want my money back.", "Please replace the item."),
        ("Please do refund my purchase.", "Please do not refund my purchase.", "Do not replace it.")],
    "schedule": [
        ("This meeting is online.", "This meeting is not online.", "We meet on Monday."),
        ("We will meet virtually.", "We will not meet virtually.", "We meet on Tuesday.")],
    "permission": [
        ("The user may edit this file.", "The user may not edit this file.", "File sharing is allowed."),
        ("Edits are permitted here.", "Edits are not permitted here.", "File sharing is prohibited.")],
    "availability": [
        ("The item is in stock.", "The item is not in stock.", "We ship free of charge."),
        ("We have units available.", "We have no units available.", "We charge for delivery.")],
    "delivery": [
        ("My parcel has arrived.", "My parcel has not arrived.", "I paid the invoice."),
        ("The package was delivered.", "The package was not delivered.", "I have yet to pay.")],
}


def pairs():
    for task, templates in PROBES.items():
        questions = {str(i):ask(r[0]) for i,r in enumerate(RULES[task])}
        for j,(pos,neg,fact) in enumerate(templates):
            for i,name in enumerate(NAMES):
                prefix = f"{name} ({ITEMS[i]}): "
                texts = [prefix + " ".join((s, fact) if i%2 else (fact, s)) for s in (pos,neg)]
                yield task, texts, questions, j==0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    seen = {norm(r["state"]) for r in read("train")}
    assert not any(norm(t) in seen for _,texts,_,_ in pairs() for t in texts)
    results = evaluate_negation(args.base, {"v3":Path("checkpoints/nano-v3"), "v4":args.out})
    print(results)
    (args.out/"negation.json").write_text(json.dumps(results,indent=2)+"\n")


def evaluate_negation(base, versions):
    results = {}
    for kind in ("reader","joint"):
        model = NanoV3(kind, base)
        results[kind] = {}
        for seed in SEEDS:
            for version, folder in versions.items():
                model.restore(folder/f"{kind}-{seed}.safetensors")
                rows = []
                for task,texts,questions,stable in pairs():
                    pred = [model.predict(t, questions) for t in texts]
                    a,b = [[p[k]["true"] > .5 for k in ("0","1")] for p in pred]
                    rows.append(dict(task=task, changed_correct=a[0] and not b[0],
                                     stable_correct=a[1]==b[1]==stable, collateral=a[1]!=b[1],
                                     joint=a==[True,stable] and b==[False,stable]))
                results[kind].setdefault(version,{})[seed] = {
                    k:mean(r[k] for r in rows) for k in rows[0] if k!="task"}
    return results


if __name__ == "__main__":
    main()
