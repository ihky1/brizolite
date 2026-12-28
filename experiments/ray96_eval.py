"""Re-run v9.5 on matched rows, preserve every prior family and score implicit commands."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import torch

from experiments.ray95_eval import evaluate_panel, summarize, HUMAN, PRIMARY as V95, V94, V93, audit, speed, fresh
from experiments.ray95_data import human, blind as prior, generate as replay
from experiments.ray96_data import OLD, norm, generate, implicit, blind
from experiments.ray_v96 import Abstract, Hybrid, CKPT, ARMS, SEEDS, evaluate

PRIMARY = ("devices","relative","exceptions")


def interval(runs,baseline,sets):
    rng = np.random.default_rng(96)
    draws = []
    for key in PRIMARY:
        groups = defaultdict(list)
        for i,(_,p) in enumerate(sets[key][::2]):
            groups[tuple(sorted(p[:2]))].append(i)
        def means(name):
            correct = np.array([s[key]["correct"] for s in runs[name]])
            pairs = correct.reshape(len(SEEDS),-1,2).all(-1)
            return np.array([pairs[:,idx].mean() for idx in groups.values()])
        d = means("abstract")-means(baseline)
        draws.append(rng.choice(d,(5000,len(d))).mean(1))
    return np.percentile(np.mean(draws,0),[2.5,97.5]).tolist()


def implicit_score(net,rows):
    gold = np.array([evaluate(p) for q,p in rows])
    out = [r for i in range(0,len(rows),64) for r in net.predict([q for q,p in rows[i:i+64]])]
    masks = np.array([r["forced"] for r in out])
    ok = masks==gold
    single = np.array([len(p)==1 for q,p in rows])
    groups = defaultdict(list)
    for (q,_),hit in zip(rows,ok):
        groups[norm(q)].append(hit)
    return dict(exact=float(ok.mean()),single=float(ok[single].mean()),double=float(ok[~single].mean()),
                unique=float(np.mean([np.mean(x) for x in groups.values()])),masks=masks.tolist())


def main():
    torch.set_num_threads(1)
    rows = generate()
    training = json.loads((CKPT/"training.json").read_text())
    assert sha256(json.dumps(rows).encode()).hexdigest()==training["sha256"]
    seen = {norm(q) for q,p in rows}
    previous = audit()
    sets = {**dict(blind()),**dict(prior()),**dict(human(OLD/"test.json",{norm(q) for q,p in replay()})),
            **dict(fresh()),**previous}
    assert not any(norm(q) in seen for v in sets.values() for q,p in v)
    indirect = implicit()
    assert not any(norm(q) in seen for q,p in indirect)
    groups = dict(primary=PRIMARY,human=HUMAN,v95=V95,v94=V94,v93=V93,legacy=[k for k in previous if k not in V93])
    report = dict(seeds=SEEDS,counts={k:len(v) for k,v in sets.items()},speed={},params={},
                  implicit_count=len(indirect),implicit_unique=len(set(norm(q) for q,p in indirect)))
    prompts = [q for k in PRIMARY for q,p in sets[k]]
    runs = {}
    for arm in ("hybrid",*ARMS):
        results = runs[arm] = []
        for seed in SEEDS:
            net = (Hybrid if arm=="hybrid" else Abstract)(arm,seed).restore(seed)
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
        print(arm,report[arm]["primary"]["paired"],report[arm]["implicit"])
    report["intervals"] = {k:interval(runs,k,sets) for k in ("hybrid","no_kd")}
    for name,value in [("summary",report),("predictions",runs),("prompts",dict(blind()))]:
        (CKPT/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
