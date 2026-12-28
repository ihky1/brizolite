"""One-step action selection. Only the simulator judges the chosen action."""
import json
from random import Random
import numpy as np
import torch

from experiments.prism08_data import ROOT,ORD,volumes
from experiments.prism09_demo import Path,legal
from experiments.prism10_demo import Search
from experiments.ray91_eval import volumes as scores,apply,prompts
from experiments.ray91_data import evaluate
from experiments.ray92_eval import Old,Decomposer,SEEDS,CKPT


def candidates(state,r):
    options = []
    for (op,i,j),after in legal(state):
        if i>=4 or j>=4 or op==13:
            continue
        if op<2:
            text = f"Pour the {ORD[i]} beaker into the {ORD[j]} beaker."
        else:
            amount = len(state[i])-len(after[i])
            text = f"Remove {amount} unit{'s' if amount>1 else ''} from the {ORD[i]} beaker."
        options.append((text,after))
    return r.sample(options,3) if len(options)>=3 else []


def forecast(model,states,texts):
    out = model.batch([[Path(s)] for s in states],texts)
    return [paths[0].state if paths else None for paths,*_ in out]


def choose(predictions,mask,target):
    for i,state in enumerate(predictions):
        if state is not None and mask is not None and apply(mask,scores(state))[target]:
            return i
    return 0


def main():
    torch.set_num_threads(3)
    r = Random(92)
    tasks = []
    for scene in json.loads((ROOT/"test.json").read_text()):
        state = volumes(scene["initial_env"])
        options = candidates(state,r)
        if options:
            tasks.append((state,options))
    model = Search()
    preds = []
    for i in range(0,len(tasks),24):
        states,texts = zip(*[(s,t) for s,opts in tasks[i:i+24] for t,_ in opts])
        preds.extend(forecast(model,states,texts))
    queries,codes = zip(*list(prompts())[:24])
    truth = [evaluate(p) for p in codes]
    runs = {"oracle_rule":truth}
    for arm,cls in [("v91",Old),("v92",Decomposer)]:
        for seed in SEEDS:
            runs[f"{arm}-{seed}"] = [m for m,t in cls("parser",seed).restore(seed).infer(list(queries))]
    hits = {k:[] for k in [*runs,"random","first"]}
    eligible = 0
    sizes = []
    for i,(before,opts) in enumerate(tasks):
        count = 0
        for j,mask in enumerate(truth):
            gold = np.stack([apply(mask,scores(after)) for _,after in opts])
            for target in range(4):
                if gold[:,target].sum()!=1:
                    continue
                count += 1
                hits["random"].append(1/3)
                hits["first"].append(int(gold[0,target]))
                for k,programs in runs.items():
                    action = choose(preds[3*i:3*i+3],programs[j],target)
                    hits[k].append(int(gold[action,target]))
        eligible += count>0
        sizes.append(count)
    result = dict(scenes=len(tasks),eligible=eligible,decisions=len(hits["first"]),
                  unhandled=preds.count(None),forecasts=len(preds),accuracy={k:float(np.mean(v)) for k,v in hits.items()})
    offsets = np.cumsum([0,*sizes])
    diff = np.mean([hits["v92-"+str(seed)] for seed in SEEDS],0)-np.mean([hits["v91-"+str(seed)] for seed in SEEDS],0)
    sums = np.diff(np.r_[0,np.cumsum(diff)][offsets])
    rng = np.random.default_rng(92)
    idx = rng.integers(len(tasks),size=(5000,len(tasks)))
    draws = sums[idx].sum(1)/np.array(sizes)[idx].sum(1)
    result["paired"] = [float(diff.mean()),*np.quantile(draws,[.025,.975]).tolist()]
    print(result)
    (CKPT/"planning.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
