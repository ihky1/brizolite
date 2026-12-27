"""Re-run v0.5 and v0.6 on identical held-out trajectories on the same CPU."""
import argparse
import json
from itertools import permutations

import torch

from experiments import vprism05 as old
from experiments.prism05_data import NEW_WORLDS, LENGTHS, examples, render, trace, interventions
from experiments.vprism06 import ROOT, ARMS, predict, load


def rate(x):
    return x.float().mean().item()


def tests(length):
    return [r for w in NEW_WORLDS for r in examples(w,length)]


def previous(bundle,rows,alias=False):
    state = torch.tensor([s for _,s,_ in rows])
    result = []
    for i in range(len(rows[0][2])):
        state = old.predict(bundle,[(0 if alias else w,tuple(x),(p[i],))
                                    for (w,_,p),x in zip(rows,state.tolist())])
        result.append(state)
    return torch.stack(result,1)


def evaluate(rows,pred):
    truth = torch.tensor([trace(s,p) for _,s,p in rows])
    initial = torch.tensor([s for _,s,_ in rows])
    return dict(count=len(rows),path=rate((pred==truth).flatten(1).all(1)),
                **old.scores(pred[:,-1],truth[:,-1],initial))


def intervention_eval(bundle,length):
    cases = [r for w in NEW_WORLDS for r in interventions(w,length)]
    texts = [render(w,s,p) for w,s,a,b,_ in cases for p in (a,b)]
    target = torch.tensor([trace(s,p)[-1] for _,s,a,b,_ in cases for p in (a,b)]).view(-1,2,4)
    pred = predict(bundle,texts)[:,-1].view(-1,2,4)
    return old.causal_scores(pred,target,torch.tensor([dst for *_,dst in cases]))


def invariance(bundle):
    rows = tests(4)
    texts = [render(*r) for r in rows]
    original = predict(bundle,texts)
    matched = 0
    for order in permutations(range(4)):
        reordered = []
        for text in texts:
            title,rest = text.split(": ")
            fields,suffix = rest.split(". ",1)
            fields = fields.split(", ")
            reordered.append(title+": "+", ".join(fields[i] for i in order)+". "+suffix)
        matched += int((predict(bundle,reordered)==original[:,:,list(order)]).flatten(1).all(1).sum())
    renamed = []
    for text in texts:
        fields = text.split(": ")[1].split(". ")[0].split(", ")
        for i,f in enumerate(fields):
            text = text.replace(f.split()[0],f"Unseen_{i}")
        renamed.append(text)
    return dict(total=len(rows)*24,permutation_matches=matched,
                rename_agreement=rate((predict(bundle,renamed)==original).flatten(1).all(1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    baseline = parser.parse_args().baseline
    torch.set_num_threads(4)
    ROOT.mkdir(exist_ok=True,parents=True)
    results = {}
    for arm in ARMS:
        bundle = old.load(arm) if baseline else load(arm)
        arm_results = dict(paths={},control={})
        for n in LENGTHS:
            rows = tests(n)
            if baseline:
                pred = previous(bundle,rows)
                other = previous(bundle,rows,True)
            else:
                texts = [render(*r) for r in rows]
                pred = predict(bundle,texts)
                other = predict(bundle,texts,False)
            arm_results["paths"][n] = evaluate(rows,pred)
            arm_results["control"][n] = evaluate(rows,other)
            print(arm,n,arm_results["paths"][n]["exact"],arm_results["control"][n]["exact"])
        if not baseline:
            arm_results["causal"] = {n:intervention_eval(bundle,n) for n in (2,3,4)}
            arm_results["invariance"] = invariance(bundle)
            print(arm,arm_results["causal"],arm_results["invariance"])
        results[arm] = arm_results
    path = ROOT/("baseline.json" if baseline else "results.json")
    path.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
