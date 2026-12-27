"""Exhaustive single-step check of the bounded simulator including each command and state."""
import json

import torch

from experiments.prism05_data import OPS, STATES, render, trace
from experiments.vprism06 import ARMS, ROOT, load, predict


def main():
    torch.set_num_threads(4)
    results = {}
    for arm in ARMS:
        bundle = load(arm)
        wrong = []
        count = 0
        for op in OPS:
            for start in range(0,len(STATES),512):
                rows = STATES[start:start+512]
                texts = [render(8,s,(op,)) for s in rows]
                predictions = predict(bundle,texts)[:,0].tolist()
                for text,s,p in zip(texts,rows,predictions):
                    y = trace(s,(op,))[0]
                    if tuple(p)!=y:
                        count += 1
                        if len(wrong)<5:
                            wrong.append(dict(text=text,expected=y,prediction=p))
        results[arm] = dict(total=len(OPS)*len(STATES),errors=count,examples=wrong)
        print(arm,count,"errors")
    (ROOT/"exhaustive.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
