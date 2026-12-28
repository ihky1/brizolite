"""Reproduce the v8.3 scorer and compare whole rank groups."""
from hashlib import sha256
import json
import sys
import numpy as np
import torch

from experiments.ray83_eval import (DATA, Semantic, SEEDS, average, compare, resample, legacy,
    alchemy, retrieval, validation, evaluate, supplement, score)
from experiments.ray83_diagnosis import probes
from experiments.ray84_data import HELD, ROOT, panel
from experiments.v84 import Rules, CKPT


def rank_metrics(pred,gold):
    ok = pred==gold
    metrics = dict(rank=ok.mean((1,2,3)),exact=ok.all(3).mean((1,2)),
                   both=ok.all(2).mean((1,2)),flip=(pred[:,:,0]!=pred[:,:,1]).mean((1,2)))
    for i,k in enumerate(HELD):
        metrics[k] = ok[:,i].mean((1,2))
    return metrics


def run(arm):
    torch.set_num_threads(4)
    CKPT.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    inputs = list(panel())
    shape = (200,4,2,4)
    gold = np.array([y for d,q,y in inputs],bool).reshape(shape)
    raw = []
    report = {}
    from experiments.ray83_data import ROOT as cache
    if arm not in ("v83","v84"):
        raise ValueError(arm)
    use_cache = arm=="v83" and (cache/"v83.json").exists()
    if not use_cache:
        rows = [json.loads(x) for x in (DATA/"boolq.jsonl").read_text().splitlines()]
        sets = dict(legacy())
        sets["boolq"] = ([(r["passage"],r["question"]+"?") for r in rows],np.array([r["label"] for r in rows],bool))
        pools,targets = zip(*alchemy())
        actions = [p for pool in pools for p in pool]
        assert len(targets)==899 and all(any(t) for t in targets)
        candidates = list(retrieval(DATA/"scifact.zip"))
        rte,copa = validation("RTE"),validation("COPA")
    else:
        from experiments.v83 import CKPT as old
        prior = json.loads((old/"v83.json").read_text())["seeds"]
        cached = json.loads((cache/"v83.json").read_text())
    for i,seed in enumerate(SEEDS):
        model = (Semantic() if arm=="v83" else Rules()).restore(seed)
        if use_cache:
            stats,hits = prior[str(seed)],cached[i]
            hits.pop("bm25")
        else:
            stats,hits = evaluate(model,sets,actions,targets,candidates,rte,copa)
            supplement(model,candidates,stats,hits)
        pred = score(model,[(d,q) for d,q,y in inputs]).numpy().reshape(shape)>=0
        metrics = rank_metrics(pred,gold)
        second = score(model,list(probes())).numpy().reshape(200,2,4)>=0
        metrics["second_only"] = (second==[False,True,False,False]).all(2).mean(1)
        metrics["remaining"] = np.array(hits["fresh"])[200:]
        for k,v in metrics.items():
            hits[k] = v.tolist()
            stats[k] = float(v.mean())
        report[seed] = stats
        raw.append(hits)
        print(arm,seed,stats["rank"],stats["exact"],stats["remaining"],flush=True)
    (ROOT/f"{arm}.json").write_text(json.dumps(raw))
    (CKPT/f"{arm}.json").write_text(json.dumps(report,indent=2)+"\n")


def summarize():
    raw = {}
    report = dict(means={},sha256={})
    for arm in ("v83","v84"):
        rows = json.loads((ROOT/f"{arm}.json").read_text())
        stats = json.loads((CKPT/f"{arm}.json").read_text())
        raw[arm] = {k:np.array([r[k] for r in rows],float) for k in rows[0]}
        means = average(list(stats.values()))
        assert all(np.isclose(v.mean(),means[k]) for k,v in raw[arm].items())
        report["means"][arm] = means
    base,new = raw["v83"],raw["v84"]
    paired = compare(new,base)
    for k,n in (("remaining",3),("fresh",4),("fresh_both",4),("fresh_flip",4)):
        v = (new[k]-base[k]).mean(0).reshape(n,-1)
        samples = resample(v,np.random.default_rng(84))
        paired[k] = [float(v.mean()),*np.quantile(samples,[.025,.975]).tolist()]
    report["paired"] = paired
    for path in sorted(CKPT.glob("*.safetensors")):
        report["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    for name in sys.argv[1:] or ("v83","v84","summary"):
        summarize() if name=="summary" else run(name)
