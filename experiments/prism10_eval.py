"""Online evaluation with a shared cache of frozen logits, disabled for latency."""
import json
from time import perf_counter_ns

import numpy as np
import torch

from experiments.prism08_data import ROOT, event, volumes
from experiments.prism08_demo import apply_event
from experiments.prism09_demo import Path
from experiments.prism10_data import synthetic
from experiments.prism10_demo import Search
from experiments.vprism10 import CKPT


def evaluate(search,scenes,mode):
    n = len(scenes)
    length = len(scenes[0]["utterances"])
    hits = np.zeros((n,length),dtype=bool)
    active = {i:[Path(volumes(s["initial_env"]))] for i,s in enumerate(scenes)}
    revisions = fixed = spoiled = binding = issued = invalid = 0
    for t in range(length):
        ids = list(active)
        texts = [scenes[i]["utterances"][t]["instruction"] for i in ids]
        outputs = search.batch(list(active.values()),texts,mode)
        for i,(new,rank,bad,question) in zip(ids,outputs,strict=True):
            invalid += int(bad)
            if question:
                del active[i]
                continue
            issued += 1
            old = active[i]
            gold = scenes[i]["utterances"]
            before = volumes(gold[t-1]["after_env"] if t else scenes[i]["initial_env"])
            after = volumes(gold[t]["after_env"])
            if rank and old[rank].state!=old[0].state:
                revisions += 1
                fixed += int(old[rank].state==before)
                spoiled += int(old[0].state==before)
            binding += event(old[rank].state,new[0].state)[1:]==event(before,after)[1:]
            hits[i,t] = new[0].state==after
            active[i] = new
    return dict(complete=len(active),final=int(hits[:,-1].sum()),perfect=int(hits.all(1).sum()),
                issued=issued,invalid=invalid,binding=binding/(n*length),correct=hits.sum(0).tolist(),
                revisions=revisions,fixed=fixed,spoiled=spoiled),hits


def panel(search,scenes):
    search.cache = {}
    n = len(scenes)
    summary = dict(n=n)
    copy = gold = changed = 0
    for s in scenes:
        initial = state = volumes(s["initial_env"])
        for u in s["utterances"]:
            target = volumes(u["after_env"])
            changed += state != target
            state = apply_event(state,event(state,target))
            assert state == target
        gold += 1
        copy += state==initial
    summary.update(copy_final=copy,gold_perfect=gold,changed=changed)
    hits = {}
    for mode in ("v09","verify","full"):
        summary[mode],hits[mode] = evaluate(search,scenes,mode)
        print(mode,summary[mode]["perfect"],summary[mode]["final"],flush=True)
    ids = np.random.default_rng(17).integers(n,size=(5000,n))
    for name,metric in [("path",lambda x:x.all(1)),("final",lambda x:x[:,-1])]:
        delta = metric(hits["full"]).astype(int)-metric(hits["v09"])
        summary[name+"_delta"] = [float(delta.mean()),*np.quantile(delta[ids].mean(1),[.025,.975]).tolist()]
    return summary,hits["full"]


def main():
    torch.set_num_threads(4)
    search = Search(cache=True)
    real = json.loads((ROOT/"test.json").read_text())
    report = {}
    for name,scenes in [("human",real)]+[
        (domain+str(length),list(synthetic(990+length,100,length,domain=="game")))
        for length in (10,20) for domain in ("warehouse","game")]:
        print(name,flush=True)
        report[name],_ = panel(search,scenes)
        (CKPT/"rollout.json").write_text(json.dumps(report,indent=2)+"\n")
    torch.set_num_threads(1)
    search.cache = None
    for mode in ("v09","full"):
        times = []
        for i,s in enumerate(real[:56]):
            paths = [Path(volumes(s["initial_env"]))]
            for u in s["utterances"]:
                start = perf_counter_ns()
                new = search.batch([paths],[u["instruction"]],mode)[0][0]
                elapsed = (perf_counter_ns()-start)/1e6
                if i>=4:
                    times.append(elapsed)
                paths = new or paths
        report[mode+"_ms"] = np.percentile(times,[50,95]).tolist()
    (CKPT/"rollout.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
