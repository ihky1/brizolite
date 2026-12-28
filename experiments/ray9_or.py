"""Exploratory grammar-assisted OR, limited to explicit disjunctions."""
import json
import re
import numpy as np
import torch

from experiments.ray9_eval import scenarios
from experiments.ray9_data import pack
from experiments.ray_v9 import ARMS,SEEDS,CKPT,Decision


def split(rule):
    m = re.fullmatch(r"(?:finish|place either) (first|second|third|fourth|last) or (first|second|third|fourth|last)",rule)
    if not m:
        return None
    return ["finish "+("fourth" if x=="last" else x) for x in m.groups()]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    examples = [(d,q,y) for i,(d,q,y) in enumerate(scenarios()) if i%34<8 and split(q)]
    assert len(examples)==1200
    report = dict(covered=len(examples),total=1600,arms={})
    for arm in ARMS:
        net = Decision(arm)
        rows = [(d,r,y) for d,q,y in examples for r in [q,*split(q)]]
        chunks = [pack(net.tok,rows[i:i+120],arm) for i in range(0,len(rows),120)]
        y = np.array([y for d,q,y in examples],bool)
        report["arms"][arm] = {}
        for seed in SEEDS:
            net.restore(seed)
            s = torch.cat([net(torch.from_numpy(x),torch.from_numpy(v)) for x,v,_ in chunks])
            pred = s.reshape(-1,3,4).numpy()>=0
            stats = {}
            for key,answer in (("direct",pred[:,0]),("explicit_or",pred[:,1:].any(1))):
                stats[key] = dict(accuracy=float((answer==y).mean()),exact=float((answer==y).all(1).mean()))
            report["arms"][arm][seed] = stats
    print(report)
    (CKPT/"or.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
