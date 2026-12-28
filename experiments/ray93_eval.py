"""Frozen wording pairs and legacy retention."""
from itertools import permutations
from experiments.ray92_eval import panels, measure, stats, SEEDS
from experiments.ray93_data import generate, VOCAB, replay
from experiments.ray91_data import generate as v91, evaluate
from pathlib import Path

OUT = Path("checkpoints/ray-v9.3")


def fresh():
    rows = []
    for a,b in permutations(range(1,5),2):
        x,y = VOCAB[a],VOCAB[b]
        for q in (f"To qualify, you must finish {x} or {y}.",
                  f"Only {x} and {y} place qualify."):
            rows.append((q,[a,b,9]))
        for q in (f"Rule out both {x} and {y} place.",
                  f"Finish neither {x} nor {y}."):
            rows.append((q,[a,b,9,7]))
    yield "wording",rows
    rows = []
    for a in range(1,7):
        x = VOCAB[a] if a<5 else "in the "+VOCAB[a]
        for start in ["The result must be ","Make sure you end up ","The goal is to finish ","Your final position should be "]:
            rows.append((start+x+".",[a]))
    yield "atomic",rows
    rows = []
    for a,b in permutations(range(1,5),2):
        x,y = VOCAB[a],VOCAB[b]
        for q in (f"By battery life, pick phones ranked {x} or {y}.",
                  f"Using battery life alone, select phones in either {x} or {y} place."):
            rows.append((q,[a,b,9]))
    yield "phones",rows


def audit():
    tests = dict([*fresh(),*panels()])
    for name,rows in tests.items():
        assert all(evaluate(a)==evaluate(b) for (_,a),(_,b) in zip(rows[::2],rows[1::2]))
    for gen in (v91,replay,generate):
        seen = {q.lower().strip("!. ") for q,_ in gen()}
        for name,rows in tests.items():
            overlap = [q for q,p in rows if q.lower().strip("!. ") in seen]
            assert not overlap,(name,overlap[:3])
    return tests

import json
import platform
from time import perf_counter
import numpy as np
import torch
from experiments.ray_v91 import Decomposer as Old
from experiments.ray_v92 import Decomposer as Control
from experiments.ray_v93 import Decomposer

PRIMARY = ("wording","atomic","phones")


def speed(net,phrases):
    ms = []
    for i in range(276):
        start = perf_counter()
        net.infer([phrases[i%len(phrases)]])
        ms.append((perf_counter()-start)*1000)
    return dict(cpu=platform.machine(),threads=1,warmup=20,n=256,
                p50_p95=np.percentile(ms[20:],[50,95]).tolist())


def summary(runs,tests):
    result = {k:stats([run[k] for run in runs]) for k in tests}
    for group,keys in (("transfer",PRIMARY),("retention",list(tests)[3:])):
        result[group] = {m:float(np.mean([result[k][m] for k in keys]))
                         for m in ("mean","paired","flip","agreement","accuracy")}
    return result


def compare(runs,tests):
    rng = np.random.default_rng(93)
    draws = []
    for name in PRIMARY:
        groups = {}
        for j,(_,p) in enumerate(tests[name][::2]):
            groups.setdefault(tuple(sorted(t for t in p if t<=6)),[]).append(j)
        def paired(arm):
            x = np.array([s[name]["correct"] for s in runs[arm]]).reshape(3,-1,2).all(2)
            return np.array([x[:,idx].mean() for idx in groups.values()])
        d = paired("v93")-paired("v92")
        draws.append(rng.choice(d,(5000,len(d))).mean(1))
    return np.percentile(np.mean(draws,0),[2.5,97.5]).tolist()


def main():
    torch.set_num_threads(1)
    tests = audit()
    runs,report = {},dict(counts={k:len(v) for k,v in tests.items()},seeds=SEEDS)
    for arm,model in [("v91",Old),("v92",Control),("v93",Decomposer)]:
        results = []
        for seed in SEEDS:
            net = model("parser",seed).restore(seed)
            results.append({k:measure(net,v) for k,v in tests.items()})
            if seed==17:
                report[arm+"_speed"] = speed(net,[q for k in PRIMARY for q,_ in tests[k]])
                report[arm+"_params"] = [sum(p.numel() for p in net.parameters()),
                                         sum(p.numel() for p in net.trainable().values())]
            if model!=Old:
                results[-1]["raw_invalid"] = {k:measure(net,v,True)["invalid"] for k,v in tests.items()}
        runs[arm] = results
        report[arm] = summary(results,tests)
        print(arm,report[arm]["transfer"])
    report["paired_delta_ci"] = compare(runs,tests)
    for name,value in [("summary",report),("predictions",runs),("prompts",tests)]:
        (OUT/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
