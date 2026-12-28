"""Exploratory: preserve every program and replace only its wording frame."""
import json
import torch
from experiments.ray94_data import TEXT,WORDS,generate,fresh
from experiments.ray_v94 import CKPT,Decomposer,SEEDS,ARMS
from experiments.ray93_eval import measure


def main():
    torch.set_num_threads(1)
    seen = {q for q,_ in generate()}
    report = {}
    for family,(name,rows) in enumerate(fresh()):
        familiar = []
        for i,(_,p) in enumerate(rows):
            pattern = TEXT[2*family+(i%4)//2][i%2]
            q = pattern.format(a=WORDS[p[0]],b=WORDS[p[1]])
            familiar.append((q,p))
        item = report[name] = dict(n=len(rows),seen=sum(q in seen for q,p in familiar))
        for arm in ARMS:
            item[arm] = []
            for seed in SEEDS:
                net = Decomposer(arm,seed).restore(seed)
                s = measure(net,familiar)
                item[arm].append([s["exact"],s["paired"]])
    (CKPT/"probe.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
