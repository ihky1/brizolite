"""One scoring path for v9.3 and all v9.4 arms. Bootstrap matched families."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import torch

from experiments.ray93_eval import audit, speed, measure, stats, PRIMARY as TRANSFER
from experiments.ray_v93 import Decomposer as Old
from experiments.ray94_data import fresh, generate, evaluate
from experiments.ray_v94 import Decomposer, ARMS, SEEDS, CKPT

PRIMARY = ("lists","overlap","scope")


def summarize(results,sets):
    panels = {k:stats([s[k] for s in results]) for k in sets}
    for label,keys in (("primary",PRIMARY),("transfer",TRANSFER),
                       ("legacy",[k for k in sets if k not in PRIMARY+TRANSFER])):
        panels[label] = {m:float(np.mean([panels[k][m] for k in keys]))
                         for m in ("mean","paired","flip","agreement","accuracy")}
        paired = [float(np.mean([s[k]["paired"] for k in keys])) for s in results]
        panels[label].update(paired_seeds=paired,sd=float(np.std(paired,ddof=1)))
    return panels


def compare(runs,baseline,arm,sets):
    rng = np.random.default_rng(94)
    draws = []
    for key in PRIMARY:
        groups = defaultdict(list)
        for i,(_,p) in enumerate(sets[key][::2]):
            groups[tuple(sorted(p[:2]))].append(i)
        def means(name):
            correct = np.array([s[key]["correct"] for s in runs[name]])
            pairs = correct.reshape(len(SEEDS),-1,2).all(-1)
            return np.array([pairs[:,idx].mean() for idx in groups.values()])
        d = means(arm)-means(baseline)
        draws.append(rng.choice(d,(5000,len(d))).mean(1))
    return np.percentile(np.mean(draws,0),[2.5,97.5]).tolist()


@torch.inference_mode()
def direct_calibration(net,rows):
    ids = net.tok([q for q,p in rows],padding=True,return_tensors="pt").input_ids
    probs = net(ids).sigmoid().numpy()
    gold = np.array([[int(bool(evaluate(p)&k)) for k in (1,2,4,8)] for _,p in rows])
    return float(np.mean((probs-gold)**2))


def main():
    torch.set_num_threads(1)
    sets = {**dict(fresh()),**audit()}
    training = json.loads((CKPT/"training.json").read_text())
    rows = list(generate())
    assert training["sha256"]==sha256(json.dumps(rows).encode()).hexdigest()
    seen = {q.lower().strip("!. ") for q,p in rows}
    assert not any(q.lower().strip("!. ") in seen for v in sets.values() for q,p in v)
    prompts = [q for k in PRIMARY for q,p in sets[k]]
    report = dict(seeds=SEEDS,counts={k:len(v) for k,v in sets.items()},speed={},params={})
    runs = {}
    for arm in ("v93",*ARMS):
        results = runs[arm] = []
        for seed in SEEDS:
            net = (Old("parser",seed) if arm=="v93" else Decomposer(arm,seed)).restore(seed)
            s = {k:measure(net,v) for k,v in sets.items()}
            for k in PRIMARY:
                # A quartet is correct only when both sides and both phrasings pass.
                s[k]["quartet"] = float(np.array(s[k]["correct"]).reshape(-1,4).all(1).mean())
                if arm=="direct":
                    s[k]["brier"] = direct_calibration(net,sets[k])
            if seed==17:
                report["speed"][arm] = speed(net,prompts)
                report["params"][arm] = [sum(p.numel() for p in net.parameters()),
                                         sum(p.numel() for p in net.trainable().values())]
            results.append(s)
        summary = report[arm] = summarize(results,sets)
        if arm=="direct":
            for k in sets:
                summary[k]["program"] = None
                for s in results:
                    s[k]["program"] = None
            summary["primary"]["brier"] = float(np.mean([s[k]["brier"] for s in results for k in PRIMARY]))
        summary["primary"]["quartet"] = float(np.mean([s[k]["quartet"] for s in results for k in PRIMARY]))
        print(arm,summary["primary"])
    report["paired_ci"] = {k:compare(runs,k,"parser",sets) for k in ("v93","slots","direct")}
    for name,value in [("summary",report),("predictions",runs),("prompts",sets)]:
        (CKPT/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
