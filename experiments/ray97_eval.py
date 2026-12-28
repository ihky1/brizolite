"""Crossed size x Qwen, matching seeds and paired transfer rules."""
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
import json
import numpy as np
import torch

from experiments.ray95_eval import evaluate_panel,summarize,HUMAN,PRIMARY as V95,V94,V93,audit,speed,fresh
from experiments.ray95_data import human,blind as prior,generate as replay,NUM
from experiments.ray96_data import OLD,norm,generate,implicit,blind
from experiments.ray96_eval import implicit_score,PRIMARY as V96
from experiments.ray_v97 import Scaled,CKPT,SEEDS,ARMS

PRIMARY = V94+V95+V96


def new_rules():
    rows = []
    for a,b in permutations(range(1,5),2):
        x,y = NUM[a-1],NUM[b-1]
        rows.extend([(f"Earn a medal by placing {x} or {y}.",[a,b,9]),
                     (f"The medal positions are {x} and {y}.",[a,b,9]),
                     (f"Every position other than {x} and {y} earns a medal.",[a,b,9,7]),
                     (f"Finish anywhere except {x} or {y} to earn a medal.",[a,b,9,7])])
    return rows


def intervals(runs,sets):
    rng = np.random.default_rng(97)
    draws = []
    for key in PRIMARY:
        groups = defaultdict(list)
        for i,(_,p) in enumerate(sets[key][::2]):
            groups[tuple(sorted(p[:2]))].append(i)
        def means(name):
            correct = np.array([s[key]["correct"] for s in runs[name]])
            pairs = correct.reshape(len(SEEDS),-1,2).all(-1)
            return np.array([pairs[:,idx].mean() for idx in groups.values()])
        a,b,c,d = [means(arm) for arm in ARMS]
        diff = np.stack([c-a,d-b,b-a,d-c,(d-c)-(b-a)])
        idx = rng.integers(len(groups),size=(5000,len(groups)))
        draws.append(diff[:,idx].mean(-1))
    keys = ("size_base","size_qwen","kd17","kd68","interaction")
    return dict(zip(keys,np.percentile(np.mean(draws,0),[2.5,97.5],axis=1).T.tolist()))


def panels():
    rows = generate()
    seen = {norm(q) for q,p in rows}
    previous = audit()
    sets = {**dict(blind()),**dict(prior()),**dict(human(OLD/"test.json",{norm(q) for q,p in replay()})),
            **dict(fresh()),**previous,"medals":new_rules()}
    assert not any(norm(q) in seen for v in sets.values() for q,p in v)
    groups = dict(primary=PRIMARY,human=HUMAN,v96=V96,v95=V95,v94=V94,v93=V93,
                  legacy=[k for k in previous if k not in V93])
    return sets,groups


def main():
    torch.set_num_threads(1)
    training = json.loads((CKPT/"training.json").read_text())
    assert sha256(json.dumps(generate()).encode()).hexdigest()==training["sha256"]
    assert sha256((CKPT/"teacher.json").read_bytes()).hexdigest()==training["teacher_sha256"]
    sets,groups = panels()
    indirect = implicit()
    report = dict(seeds=SEEDS,counts={k:len(v) for k,v in sets.items()},speed={},params={})
    records = json.loads((CKPT/"teacher.json").read_bytes())["records"]
    report["teacher_filter"] = dict(
        sampled=len(records), correct=sum(r["correct"] for r in records),
        stable=sum(max(r["gap"])<=.15 for r in records),
        both=sum(r["keep"] for r in records))
    prompts = [q for k in PRIMARY for q,p in sets[k]]
    runs = {}
    for arm in ARMS:
        results = runs[arm] = []
        for seed in SEEDS:
            net = Scaled(arm,seed).restore(seed)
            s = {k:evaluate_panel(net,v) for k,v in sets.items()}
            s["implicit"] = implicit_score(net,indirect)
            results.append(s)
            if seed==17:
                report["speed"][arm] = speed(net,prompts)
                report["params"][arm] = [sum(p.numel() for p in net.parameters()),
                                         sum(p.numel() for p in net.trainable().values())]
        report[arm] = {k:summarize(results,v) for k,v in groups.items()}
        report[arm].update({k:summarize(results,[k]) for k in sets})
        report[arm]["implicit"] = {k:float(np.mean([s["implicit"][k] for s in results]))
                                    for k in ("exact","single","double","unique")}
        print(arm,report[arm]["primary"]["paired"],flush=True)
    report["intervals"] = intervals(runs,sets)
    for name,value in [("summary",report),("predictions",runs),("prompts",{"medals":new_rules()})]:
        (CKPT/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
