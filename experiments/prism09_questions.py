"""Measure request for clarification and successful retry, without an oracle in inference."""
import json
from random import Random

import torch

from experiments.prism08_data import COLORS, ORD
from experiments.prism09_demo import Path, batch, load
from experiments.vprism09 import CKPT


def cases():
    rng = Random(93)
    for i in range(256):
        a,b = rng.sample(range(7),2)
        color = rng.choice(list(COLORS))
        state = [rng.choice([x for x in COLORS if x != color])*rng.randrange(4) for _ in range(7)]
        state[a] = state[b] = color*rng.randint(1,4)
        ref = "it" if i%2 else "the "+COLORS[color]+" beaker"
        text = rng.choice(["Please empty one unit from ","Can you remove a unit from "])
        yield state,text+ref+"?",text+"the "+ORD[a]+" beaker?",a


def main():
    torch.set_num_threads(4)
    report = {}
    states,unclear,clear,indices = zip(*cases())
    groups = [[Path(s)] for s in states]
    for arm in ("v08","repeat","expanded"):
        reader = load(arm)
        asks = [bool(q) for _,_,_,q in batch(reader,groups,unclear)]
        responses = list(batch(reader,groups,clear))
        correct = []
        for (paths,*_),s,i in zip(responses,states,indices):
            target = s.copy()
            target[i] = target[i][:-1]
            correct.append(bool(paths) and paths[0].state == target)
        report[arm] = dict(n=len(groups),asked=sum(asks),clear_correct=sum(correct),
                           clear_refusals=sum(bool(r[-1]) for r in responses),
                           asked_then_correct=sum(a and c for a,c in zip(asks,correct)))
    print(report)
    (CKPT/"clarify.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
