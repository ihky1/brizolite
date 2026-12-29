"""Paired calibration and change sensitivity. No threshold fitting."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('checkpoints/ray-v11')


def calibration(p,y):
    p = np.clip(np.asarray(p,dtype=float),1e-8,1-1e-8)
    y = np.asarray(y,dtype=bool)
    correct = (p>.5)==y
    confidence = np.maximum(p,1-p)
    bins = np.minimum((confidence*10).astype(int),9)
    gaps = np.bincount(bins,weights=confidence-correct,minlength=10)
    return dict(n=len(p),accuracy=float(correct.mean()),confidence=float(confidence.mean()),
                ece=float(abs(gaps).sum()/len(p)),brier=float(((p-y)**2).mean()),
                nll=float(-np.log(np.where(y,p,1-p)).mean()))


def effect(diff):
    rng = np.random.default_rng(11)
    draws = rng.choice(diff,(5000,len(diff))).mean(1)
    return dict(delta=float(diff.mean()),ci=np.percentile(draws,[2.5,97.5]).tolist())


def analyze():
    hold = json.loads((ROOT/'holdout.json').read_text())['arms']
    jev = json.loads((ROOT/'jev.json').read_text())
    out = {'holdout':{},'contrast':{},'effects':{}}
    complete,pair = {},{}
    for k,item in hold.items():
        p = np.array(item['probabilities'])
        y = np.tile([1,0,0,1],160)
        z = (p>.5).reshape(-1,2,2)
        complete[k] = (z==np.eye(2,dtype=bool)).all((1,2)).reshape(8,20).mean(1)
        out['holdout'][k] = dict(**calibration(p,y),
            fact_flip=float((z[:,0]!=z[:,1]).mean()),
            question_flip=float((z[:,:,0]!=z[:,:,1]).mean()),
            constant=float((z==z[:,:1,:1]).all((1,2)).mean()))
    from experiments.ray103_jev import cases
    numeric = np.array([any(c.isdigit() for c in r['context']) for r in cases()]).reshape(48,2).any(1)
    for k,item in jev.items():
        p = np.array(item['scores'])
        y = np.tile([1,0],48)
        pair[k] = ((p>.5)==y).reshape(12,4,2).all(2).mean(1)
        both = ((p>.5)==y).reshape(-1,2).all(1)
        out['contrast'][k] = dict(**calibration(p,y),groups={
            key:dict(pairs=int(mask.sum()),both=int(both[mask].sum()))
            for key,mask in [('digits',numeric),('no_digits',~numeric)]})
    for a,b in [('partial','control'),('full','control'),('full','partial'),
                ('full','full-0'),('partial','partial-0')]:
        out['effects'][a+' minus '+b] = dict(complete=effect(complete[a]-complete[b]),
                                              paired=effect(pair[a]-pair[b]))
    (ROOT/'analysis.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    analyze()
