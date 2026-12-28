"""Matched offline run, including fresh paired rules and locked rank fusion."""
from hashlib import sha256
import json
import sys

import numpy as np
import torch

from brizolite.transfer66 import HELD as OLD_RULES
from experiments.ray82_eval import (
    DATA, Preserved, alchemy, evaluate, legacy, ndcg, retrieval, score, validation)
from experiments.ray82_summary import average, compare, resample
from experiments.ray83_data import ROOT, HELD
from experiments.ray83_panels import fresh
from experiments.v83 import CKPT, Semantic, SEEDS


def fuse(values):
    positions = np.arange(1,len(values)+1)
    order = np.argsort(-np.asarray(values),kind="stable")
    ranks = np.empty_like(positions)
    ranks[order] = positions
    return np.argsort(-(.7/(10+positions)+.3/(10+ranks)),kind="stable")


def supplement(model,candidates,stats,hits):
    rows = list(fresh())
    pred = score(model,[(d,q) for _,d,q,_ in rows]).numpy()>=0
    ok = (pred==[y for _,_,_,y in rows]).reshape(-1,2)
    extra = dict(fresh=ok.mean(1),fresh_both=ok.all(1),fresh_flip=pred[::2]!=pred[1::2])
    s = score(model,[p for group,_,_ in candidates for p in group],1).sigmoid().numpy()
    groups = np.split(s,np.cumsum([len(g) for g,_,_ in candidates])[:-1])
    extra["hybrid"] = np.array([ndcg([gold[i] for i in fuse(v)],n)
                                for v,(_,gold,n) in zip(groups,candidates,strict=True)])
    for key,values in extra.items():
        stats[key] = float(values.mean())
        hits[key] = values.tolist()
    for key,families in (("fresh",HELD),("new_rules",OLD_RULES)):
        stats[key+"_families"] = dict(zip(families,np.array(hits[key]).reshape(4,-1).mean(1).tolist(),strict=True))


def run(arm):
    if arm not in ("v82","v83"):
        raise ValueError(arm)
    CKPT.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    rows = [json.loads(x) for x in (DATA/"boolq.jsonl").read_text().splitlines()]
    sets = dict(legacy())
    sets["boolq"] = ([(r["passage"],r["question"]+"?") for r in rows],np.array([r["label"] for r in rows],bool))
    pools,targets = zip(*alchemy())
    actions = [p for pool in pools for p in pool]
    assert len(targets)==899 and all(any(t) for t in targets)
    candidates = list(retrieval(DATA/"scifact.zip"))
    rte,copa = validation("RTE"),validation("COPA")
    raw = []
    bm25 = [ndcg(g,n) for _,g,n in candidates]
    report = dict(seeds={},bm25=float(np.mean(bm25)),candidates=len(actions),unhandled=0)
    for seed in SEEDS:
        model = (Preserved() if arm=="v82" else Semantic()).restore(seed)
        stats,hits = evaluate(model,sets,actions,targets,candidates,rte,copa)
        supplement(model,candidates,stats,hits)
        hits["bm25"] = bm25
        report["seeds"][seed] = stats
        report["groups"] = {k:len(v) for k,v in hits.items()}
        raw.append(hits)
        print(arm,seed,stats["fresh"],stats["boolq"],stats["ndcg10"],flush=True)
    (ROOT/f"{arm}.json").write_text(json.dumps(raw))
    (CKPT/f"{arm}.json").write_text(json.dumps(report,indent=2)+"\n")


def summarize():
    raw = {}
    report = dict(means={},sha256={})
    _,labels = dict(legacy())["transfer"]
    changed = np.array(labels[::2])!=labels[1::2]
    report["changed_pairs"] = int(changed.sum())
    for arm in ("v82","v83"):
        rows = json.loads((ROOT/f"{arm}.json").read_text())
        stats = json.loads((CKPT/f"{arm}.json").read_text())
        raw[arm] = {k:np.array([r[k] for r in rows],float) for k in rows[0]}
        means = average(list(stats["seeds"].values()))
        raw[arm]["changed_both"] = raw[arm]["transfer_both"][:,changed]
        means["changed_both"] = float(raw[arm]["changed_both"].mean())
        means["bm25"] = stats["bm25"]
        assert all(np.isclose(v.mean(),means[k]) for k,v in raw[arm].items())
        report["means"][arm] = means
    base,new = raw["v82"],raw["v83"]
    general = [k for k in new if not k.startswith("fresh") and k not in ("bm25","changed_both")]
    paired = compare({k:new[k] for k in general},{k:base[k] for k in general})
    def add(key,diff,n):
        values = diff.mean(0).reshape(n,-1)
        draws = resample(values,np.random.default_rng(83))
        paired[key] = [float(values.mean()),*np.quantile(draws,[.025,.975]).tolist()]
    add("changed_both",new["changed_both"]-base["changed_both"],3)
    for key in ("fresh","fresh_flip","fresh_both"):
        add(key,new[key]-base[key],4)
    for i,name in enumerate(HELD):
        add(name,(new["fresh"]-base["fresh"]).reshape(3,4,-1)[:,i],1)
    for key in ("ndcg10","hybrid"):
        add(key+"_minus_bm25",new[key]-new["bm25"],1)
    report["paired"] = paired
    for path in sorted(CKPT.glob("*.safetensors")):
        report["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    for name in sys.argv[1:] or ("v82","v83","summary"):
        summarize() if name=="summary" else run(name)
