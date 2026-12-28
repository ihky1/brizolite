"""Evaluate consecutive outputs without credit for retrospective edits."""
import json
from statistics import median, quantiles
from time import perf_counter_ns

import numpy as np
import torch

from experiments.prism08_data import ROOT, history, inventory, volumes
from experiments.prism08_demo import apply_event
from experiments.prism09_demo import Path, batch, load
from experiments.vprism09 import CKPT


def greedy(reader, groups, texts):
    rows = [dict(objects=inventory(p.state),past=p.past,text=t)
            for (p,),t in zip(groups,texts,strict=True)]
    pred = [out for j in range(0,len(rows),64) for out in reader.infer(rows[j:j+64])]
    for (p,),text,(act,c,bad) in zip(groups,texts,pred,strict=True):
        nxt = apply_event(p.state,act)
        if bad or c < reader.threshold or nxt is None:
            yield [],None,nxt is None,"stop"
        else:
            yield [Path(nxt,history(text,act))],0,False,None


def evaluate(reader, scenes, width):
    active = {i:[Path(volumes(s["initial_env"]))] for i,s in enumerate(scenes)}
    hits = np.zeros((len(scenes),5),dtype=bool)
    changes = dict(revisions=0, fixed_previous=0, spoiled_previous=0,
                   invalid=0, stops=0, recovered=0, issued=0)
    steps = []
    for t in range(5):
        ids = list(active)
        texts = [scenes[i]["utterances"][t]["instruction"] for i in ids]
        inputs = list(active.values())
        outputs = batch(reader,inputs,texts,width) if width else greedy(reader,inputs,texts)
        for i,(new,rank,invalid,question) in zip(ids,outputs,strict=True):
            changes["invalid"] += int(invalid)
            if question:
                changes["stops"] += 1
                del active[i]
                continue
            changes["issued"] += 1
            gold = scenes[i]["utterances"]
            if rank:
                old = active[i]
                previous = volumes(gold[t-1]["after_env"])
                changes["revisions"] += int(old[rank].state != old[0].state)
                changes["fixed_previous"] += int(old[0].state != previous == old[rank].state)
                changes["spoiled_previous"] += int(old[0].state == previous != old[rank].state)
            active[i] = new
            hits[i,t] = new[0].state == volumes(gold[t]["after_env"])
            changes["recovered"] += int(t>0 and not hits[i,t-1] and hits[i,t])
        steps.append(dict(active=len(active),correct=int(hits[:,t].sum()),
                          perfect=int(hits[:,:t+1].all(1).sum())))
    return dict(steps=steps,**changes),hits


def timing(reader, scenes, width):
    times = []
    for i,scene in enumerate(scenes[:56]):
        paths = [Path(volumes(scene["initial_env"]))]
        for u in scene["utterances"]:
            start = perf_counter_ns()
            new,*_ = next(batch(reader,[paths],[u["instruction"]],width))
            if i>=4:
                times.append((perf_counter_ns()-start)/1e6)
            if new:
                paths = new
    return dict(p50=median(times),p95=quantiles(times,n=100,method="inclusive")[94],n=len(times))


def baseline(scenes):
    torch.set_num_threads(4)
    reader = load("v08")
    records = {}
    for width in (4,0,1):
        key = f"v08_{width}"
        result,hits = evaluate(reader,scenes,width)
        print(key,result["steps"][-1],flush=True)
        records[key] = [result,hits.tolist()]
    torch.set_num_threads(1)
    records["v08_4"][0]["ms"] = timing(reader,scenes,4)
    return records


def main():
    scenes = json.loads((ROOT/"test.json").read_text())
    report = dict(scenarios=len(scenes))
    hits = {}
    import sys
    cache = ROOT.parent/"prism09"/"baseline.json"
    if "--baseline" in sys.argv:
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(baseline(scenes)))
        return
    records = json.loads(cache.read_text()) if "--reuse-baseline" in sys.argv else baseline(scenes)
    for k,(summary,values) in records.items():
        report[k],hits[k] = summary,np.array(values)
    for arm in ("expanded","repeat"):
        torch.set_num_threads(4)
        reader = load(arm)
        for width in (4,0,1):
            key = f"{arm}_{width}"
            report[key],hits[key] = evaluate(reader,scenes,width)
            print(key,report[key]["steps"][-1],flush=True)
        torch.set_num_threads(1)
        report[arm+"_4"]["ms"] = timing(reader,scenes,4)
        (CKPT/"rollout.json").write_text(json.dumps(report,indent=2)+"\n")
    intervals = {}
    ids = np.random.default_rng(17).integers(len(scenes),size=(5000,len(scenes)))
    for k in ("v08_4","repeat_4","expanded_1","v08_0"):
        intervals[k] = {}
        for label,metric in [("path",lambda x:x.all(1)),("final",lambda x:x[:,-1])]:
            delta = metric(hits["expanded_4"]).astype(int)-metric(hits[k])
            intervals[k][label] = [float(delta.mean()),*np.quantile(delta[ids].mean(1),[.025,.975]).tolist()]
    report["expanded_4_minus"] = intervals
    (CKPT/"rollout.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
