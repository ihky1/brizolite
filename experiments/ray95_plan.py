"""Crossed substitutions separate rule interpretation from world prediction."""
from random import Random
import json
import numpy as np
import torch
from experiments.ray92_plan import ROOT,volumes,candidates,Search,forecast,scores
from experiments.ray95_data import blind
from experiments.ray_v94 import Decomposer
from experiments.ray_v95 import Hybrid,CKPT,SEEDS,evaluate


def bits(state):
    if state is None:
        return [0]*4
    values = np.array(scores(state))
    return 1<<np.argsort(np.argsort(-values))


def main():
    torch.set_num_threads(3)
    rng = Random(92)
    tasks = []
    for scene in json.loads((ROOT/"test.json").read_text()):
        state = volumes(scene["initial_env"])
        options = candidates(state,rng)
        if options:
            tasks.append((state,options))
    model = Search()
    preds = []
    for i in range(0,len(tasks),24):
        states,texts = zip(*[(s,t) for s,opts in tasks[i:i+24] for t,_ in opts])
        preds.extend(forecast(model,states,texts))
    gold = np.array([[bits(after) for _,after in opts] for s,opts in tasks])
    estimated = np.array([bits(p) for p in preds]).reshape(gold.shape)
    questions,programs = zip(*dict(blind())["tickets"])
    rules = {"reference":[evaluate(p) for p in programs]}
    for seed in SEEDS:
        for version,net in [("v94",Decomposer("parser",seed)),("v95",Hybrid("hybrid",seed))]:
            rules[f"{version}-{seed}"] = [m for m,_ in net.restore(seed).infer(list(questions))]

    def match(states,masks):
        return (states[:,None,:,:]&np.array(masks)[None,:,None,None])!=0

    target = match(gold,rules["reference"])
    valid = target.sum(2)==1
    correct = target.argmax(2)
    counts = valid.sum((1,2))
    report = dict(scenes=len(tasks),eligible=int((counts>0).sum()),n=int(valid.sum()),
                  first=float((correct[valid]==0).mean()),forecasts=len(preds),unhandled=preds.count(None))
    for label,states in [("prism",estimated),("simulator",gold)]:
        hits = {}
        for arm,masks in rules.items():
            action = match(states,masks).argmax(2)
            hits[arm] = ((action==correct)&valid).sum((1,2))
        summary = {k:float(v.sum()/valid.sum()) for k,v in hits.items()}
        for name in ("v94","v95"):
            hits[name] = np.mean([hits[f"{name}-{s}"] for s in SEEDS],axis=0)
            summary[name] = float(hits[name].sum()/valid.sum())
        idx = np.random.default_rng(95).integers(len(tasks),size=(5000,len(tasks)))
        draws = (hits["v95"]-hits["v94"])[idx].sum(1)/counts[idx].sum(1)
        summary["delta_ci"] = np.percentile(draws,[2.5,97.5]).tolist()
        report[label] = summary
    assert report["simulator"]["reference"]==1
    (CKPT/"planning.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
