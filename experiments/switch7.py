"""Fresh triples, identical support inputs, different rules, opposite query labels."""
import json
from itertools import product
from random import Random

import torch

from brizolite.episodes import rule
from brizolite.v7 import Nano7,features
from experiments.v7 import OUT,SEEDS,baseline

FRESH = [x for x in product(range(1,13),repeat=3) if max(x)>9]
PAIRS = (("threshold","compare"),("between","sum"),("parity","ascending"))


def cases(left,right):
    rng = Random("switch7/"+left)
    cells = {(a,b):[i for i,x in enumerate(FRESH) if rule(left,x)==a and rule(right,x)==b]
             for a,b in product((False,True),repeat=2)}
    for j in range(80):
        q = rng.choice(cells[bool(j%2),not bool(j%2)])
        ids = [i for cell in cells.values() for i in rng.sample([k for k in cell if k!=q],2)]
        rng.shuffle(ids)
        ids.append(q)
        yield ids,[[rule(name,FRESH[i]) for i in ids] for name in (left,right)]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    report = {}
    for seed in SEEDS:
        model = Nano7(seed=seed)
        bank = features(model.model,FRESH)
        report[seed] = {}
        for pair in PAIRS:
            ids,labels = zip(*cases(*pair))
            y = torch.tensor(labels)
            pred = [model.head(bank[torch.tensor(ids)],y[:,i,:-1].float()*2-1)>0 for i in (0,1)]
            hit = torch.stack(pred,1)==y[:,:,-1]
            episodes = [(pair[i],record,classes[i]) for record,classes in zip(ids,labels) for i in (0,1)]
            old = torch.tensor(baseline(model.model,episodes,FRESH)).reshape(-1,2)
            old_hit = old==y[:,:,-1]
            report[seed]["/".join(pair)] = dict(v66_both=old_hit.all(1).double().mean().item(),
                v66_accuracy=old_hit.double().mean().item(),both=hit.all(1).double().mean().item(),
                accuracy=hit.double().mean().item(),changes=(pred[0]!=pred[1]).double().mean().item())
    print(report)
    (OUT/"switch.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
