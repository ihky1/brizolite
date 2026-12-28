"""Frozen synthetic logic and cross-domain human ordinal transfer."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import torch

from experiments.ray93_eval import audit, speed, PRIMARY as V93
from experiments.ray94_data import fresh, evaluate
from experiments.ray94_eval import PRIMARY as V94
from experiments.ray_v94 import Decomposer
from experiments.ray95_data import ROOT, TEST_SHA, generate, human, blind, norm, NUM
from experiments.ray_v95 import Hybrid, ARMS, SEEDS, CKPT

PRIMARY = ("tickets","conditions","veto")
HUMAN = ("remove","swap")


def score(m,gold):
    m = np.asarray(m)
    correct = m==gold
    return dict(exact=float(correct.mean()),paired=float(correct.reshape(-1,2).all(1).mean()),
                flip=float((m[::2]!=m[1::2]).mean()),masks=m.tolist(),correct=correct.tolist())


def evaluate_panel(net,rows):
    texts = [q for q,p in rows]
    gold = np.array([evaluate(p) for q,p in rows])
    if not isinstance(net,Hybrid):
        masks = [m for i in range(0,len(rows),64) for m,_ in net.infer(texts[i:i+64])]
        return score(masks,gold)
    out = [r for i in range(0,len(rows),64) for r in net.predict(texts[i:i+64])]
    result = score([r["forced"] for r in out],gold)
    for k in ("parser","direct"):
        result[k] = score([r[k] for r in out],gold)
    accepted = np.array([r["answer"] is not None for r in out])
    matches = np.array([r["parser"]==r["direct"] for r in out])
    ok = np.array(result["correct"])
    y = (gold[:,None]>>np.arange(4))&1
    probs = np.array([r["probs"] for r in out])
    result.update(brier=float(((probs-y)**2).mean()),accepted=accepted.tolist(),
                  agree=matches.tolist(),hits=int((accepted&ok).sum()),
                  overrides=sum(r["forced"]!=r["parser"] for r in out))
    return result


def summarize(results,keys):
    panels = [s[k] for s in results for k in keys]
    report = {key:float(np.mean([r[key] for r in panels])) for key in ("exact","paired","flip")}
    report["paired_seeds"] = [float(np.mean([s[k]["paired"] for k in keys])) for s in results]
    report["sd"] = float(np.std(report["paired_seeds"],ddof=1))
    report["seed_agreement"] = float(np.mean([(np.ptp([r[k]["masks"] for r in results],axis=0)==0).mean() for k in keys]))
    if "accepted" in panels[0]:
        n = sum(len(r["accepted"]) for r in panels)
        answered = sum(sum(r["accepted"]) for r in panels)
        agree = sum(sum(r["agree"]) for r in panels)
        wrong_agree = sum(sum(a and not b for a,b in zip(r["agree"],r["correct"])) for r in panels)
        report.update(n=n,answered=answered,coverage=answered/n,overrides=sum(r["overrides"] for r in panels),
                      selective=sum(r["hits"] for r in panels)/answered if answered else None,
                      agree=agree,wrong_agree=wrong_agree,brier=float(np.mean([r["brier"] for r in panels])))
        for head in ("parser","direct"):
            report[head] = float(np.mean([r[head]["paired"] for r in panels]))
    return report


def interval(runs,baseline,sets):
    rng = np.random.default_rng(95)
    draws = []
    for key in PRIMARY:
        groups = defaultdict(list)
        for i,(_,p) in enumerate(sets[key][::2]):
            groups[tuple(sorted(p[:2]))].append(i)
        def means(name):
            correct = np.array([s[key]["correct"] for s in runs[name]])
            pairs = correct.reshape(len(SEEDS),-1,2).all(-1)
            return np.array([pairs[:,idx].mean() for idx in groups.values()])
        d = means("hybrid")-means(baseline)
        draws.append(rng.choice(d,(5000,len(d))).mean(1))
    return np.percentile(np.mean(draws,0),[2.5,97.5]).tolist()


def main():
    torch.set_num_threads(1)
    rows = generate()
    train = json.loads((CKPT/"training.json").read_text())
    assert sha256(json.dumps(rows).encode()).hexdigest()==train["sha256"]
    path = ROOT/"test.json"
    assert sha256(path.read_bytes()).hexdigest()==TEST_SHA
    seen = {norm(q) for q,_ in rows}
    previous = audit()
    sets = {**dict(blind()),**dict(human(path,seen)),**dict(fresh()),**previous}
    assert not any(norm(q) in seen for v in sets.values() for q,p in v)
    groups = dict(primary=PRIMARY,human=HUMAN,v94=V94,v93=V93,legacy=[k for k in previous if k not in V93])
    report = dict(seeds=SEEDS,counts={k:len(v) for k,v in sets.items()},speed={},params={},
                  raw_commands=sum(len(s["utterances"]) for s in json.loads(path.read_bytes())))
    # Ordinal extraction ceiling on a filter that checks explicit positions.
    for key in HUMAN:
        masks = [sum(1<<(NUM.index(w)%4) for w in norm(q).split() if w in NUM) for q,p in sets[key]]
        report[key+"_lexical"] = score(masks,np.array([evaluate(p) for q,p in sets[key]]))["exact"]
    prompts = [q for k in PRIMARY for q,p in sets[k]]
    runs = {}
    for arm in ("parser","direct",*ARMS):
        results = runs[arm] = []
        for seed in SEEDS:
            net = (Hybrid if arm in ARMS else Decomposer)(arm,seed).restore(seed)
            results.append({k:evaluate_panel(net,v) for k,v in sets.items()})
            if seed==17:
                report["speed"][arm] = speed(net,prompts)
                report["params"][arm] = [sum(p.numel() for p in net.parameters()),
                                         sum(p.numel() for p in net.trainable().values())]
        report[arm] = {k:summarize(results,v) for k,v in groups.items()}
        report[arm].update({k:summarize(results,[k]) for k in sets})
        print(arm,report[arm]["primary"]["paired"],report[arm]["human"]["paired"])
    report["intervals"] = {k:interval(runs,k,sets) for k in runs if k!="hybrid"}
    for name,value in [("summary",report),("predictions",runs),
                       ("prompts",{k:v for k,v in sets.items() if k not in HUMAN})]:
        (CKPT/(name+".json")).write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
