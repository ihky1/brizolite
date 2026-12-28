"""Intervene on one object reference with the state held fixed."""
import json
from random import Random

import torch

from experiments.prism08_data import ORD
from experiments.prism09_demo import Path
from experiments.prism10_demo import Search
from experiments.vprism10 import CKPT


def main():
    torch.set_num_threads(4)
    search = Search(cache=True)
    rng = Random(107)
    report = {}
    groups,targets = [],[]
    for _ in range(256):
        state = ["".join(rng.choices("rygop",k=rng.randint(1,4))) for _ in ORD]
        for i in rng.sample(range(7),2):
            groups.append([Path(state)])
            targets.append((i,state[:i]+[state[i][:-1]]+state[i+1:]))
    for key,template in [("alchemy","Remove one unit from the {} beaker."),
                         ("warehouse","Remove 1 item from the {} crate."),
                         ("game","Spend 1 crystal from the {} slot.")]:
        texts = [template.format(ORD[i]) for i,_ in targets]
        report[key] = {}
        for mode in ("v09","full"):
            outputs = search.batch(groups,texts,mode)
            ok = [bool(new) and new[0].state == target
                  for (new,*_),(_,target) in zip(outputs,targets,strict=True)]
            report[key][mode] = dict(pairs=256,both=sum(a and b for a,b in zip(ok[::2],ok[1::2])))
    print(report)
    (CKPT/"pairs.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
