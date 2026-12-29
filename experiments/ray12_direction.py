"""Threshold-independent diagnostics. Tied scores count as half a success."""
import json
import numpy as np
from experiments.ray12_data import CKPT


def win(gap):
    return float(((gap>0)+.5*(gap==0)).mean())


def main():
    report = {}
    for arm in ('base','frozen','lora','partial'):
        raw = json.loads((CKPT/f'{arm}.json').read_text())
        z = np.array(raw['transfer']).reshape(-1,2,2)
        facts = np.stack([z[:,0,0]-z[:,1,0],z[:,1,1]-z[:,0,1]],1)
        questions = np.stack([z[:,0,0]-z[:,0,1],z[:,1,1]-z[:,1,0]],1)
        report[arm] = dict(positive_counts={k:int((np.array(raw[k])>0).sum())
                            for k in ('transfer','rte','boolq')},
                           facts=win(facts),questions=win(questions),
                           separable_squares=int(((facts>0)&(questions>0)).all(1).sum()))
    (CKPT/'direction.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
