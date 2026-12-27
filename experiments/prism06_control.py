"""Audit four-step predictions with independent rules and misassigned action embeddings."""
import json
import torch

from experiments.prism06_eval import tests
from experiments.prism05_data import render
from experiments.vprism06 import ARMS, ROOT, load, predict


def reference(initial,program):
    counts = list(initial)
    result = []
    for op,a,b,n in program:
        if op == "move":
            if counts[a]>=n and counts[b]+n<=7:
                counts[a] -= n
                counts[b] += n
        elif op == "add":
            if counts[a]+n<=7:
                counts[a] += n
        elif op == "remove":
            if counts[a]>=n:
                counts[a] -= n
        else:
            raise ValueError(op)
        result.append(counts.copy())
    return result


def main():
    torch.set_num_threads(4)
    rows = tests(4)
    texts = [render(*row) for row in rows]
    truth = torch.tensor([reference(s,p) for _,s,p in rows])
    stats = {}
    for arm in ARMS:
        head,encoded = load(arm)
        stats[arm] = {}
        for label,bank in (("normal",encoded),("rotated",encoded.roll(1,0))):
            pred = predict((head,bank),texts)
            right = (pred==truth).all(-1)
            stats[arm][label] = dict(final=int(right[:,-1].sum()),path=int(right.all(1).sum()),count=len(rows))
    print(stats)
    (ROOT/"control.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    main()
