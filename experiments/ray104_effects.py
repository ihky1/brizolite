"""Resample contrast families and whole planning scenes."""
import json
import numpy as np
import torch
from experiments.ray_v104 import ROOT,PRISM,model,Unified
from experiments.ray97_prism import worlds,planning,new_rules,evaluate


def interval(diff,n):
    rng = np.random.default_rng(104)
    idx = rng.integers(len(n),size=(5000,len(n)))
    draws = diff[idx].sum(1)/n[idx].sum(1)
    return dict(delta=float(diff.sum()/n.sum()),ci=np.percentile(draws,[2.5,97.5]).tolist())


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    _,outputs = worlds(jepa_path=PRISM/'jepa.safetensors')
    rules = list(new_rules())
    gold = [evaluate(p) for q,p in rules]
    ok = (outputs['oracle'][:,None,:,:]&np.array(gold)[None,:,None,None])!=0
    valid = ok.sum(2)==1
    n = valid.sum((1,2))
    scores = json.loads((ROOT/'jev.json').read_text())
    pair,plans = {},{}
    for arm in ('unified','control','prism'):
        p = np.array(scores[arm]['scores']).reshape(-1,4,2)
        pair[arm] = ((p[:,:,0]>.5)&(p[:,:,1]<=.5)).sum(1)
        net = Unified().load() if arm=='unified' else model(arm)
        masks = [v for v,_ in net.infer([q for q,_ in rules])]
        plans[arm] = planning(outputs['jepa_raw'],masks,valid,ok.argmax(2))
    out = {}
    for a,b in [('prism','control'),('control','unified'),('prism','unified')]:
        out[a+' minus '+b] = dict(paired=interval(pair[a]-pair[b],np.full(12,4)),
                                   plans=interval(plans[a]-plans[b],n))
    (ROOT/'paired-effects.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
