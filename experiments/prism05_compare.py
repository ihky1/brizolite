"""Matched CPU comparison on interventions in the selected worlds."""
import argparse
import json
from pathlib import Path

import torch

from experiments.prism05_data import TRAIN_WORLDS, NEW_WORLDS, examples, interventions, trace
from experiments.vprism05 import ARMS, ROOT, causal_scores, load, predict


def compare(bundle, length, worlds):
    cases = [r for w in worlds for r in interventions(w,length)]
    rows = [(w,s,p) for w,s,a,b,_ in cases for p in (a,b)]
    target = torch.tensor([trace(s,p)[-1] for _,s,p in rows]).view(-1,2,4)
    slots = torch.tensor([dst for *_,dst in cases])
    direct = predict(bundle,rows)
    state = torch.tensor([s for _,s,_ in rows])
    for step in range(length):
        state = predict(bundle,[(w,tuple(x),(p[step],)) for (w,_,p),x in zip(rows,state.tolist())])
    return {name:causal_scores(pred.view(-1,2,4),target,slots)
            for name,pred in (("direct",direct),("rollout",state))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("version",choices=("0.4","0.5"))
    parser.add_argument("--known",action="store_true")
    args = parser.parse_args()
    version = args.version
    worlds = TRAIN_WORLDS if args.known else NEW_WORLDS
    suffix = "known-"+version if args.known else version
    torch.set_num_threads(4)
    results = {}
    direct_check = {}
    for arm in ARMS:
        bundle = load(arm,Path(f"checkpoints/prism-v{version}"))
        rows = [r for w in worlds for r in examples(w,4)]
        pred = predict(bundle,rows)
        target = torch.tensor([trace(s,p)[-1] for _,s,p in rows])
        direct_check[arm] = dict(count=len(rows),correct=int((pred==target).all(1).sum()))
        print(arm, direct_check[arm])
        results[arm] = {}
        for length in (2,3,4):
            scores = compare(bundle,length,worlds)
            print(version,arm,length,[(k,round(v["effect"],4),round(v["downstream"],4))
                                      for k,v in scores.items()])
            results[arm][length] = scores
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/f"direct-check-{suffix}.json").write_text(json.dumps(direct_check,indent=2)+"\n")
    (ROOT/f"interventions-{suffix}.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
