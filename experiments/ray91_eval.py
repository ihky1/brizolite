"""Matched tests, bootstrapping instruction pairs rather than repeated scoreboards."""
from itertools import permutations
import json
from hashlib import sha256
from random import Random
import sys
import numpy as np
import torch

from experiments.ray9_eval import pack,scene,MASKS,TEMPLATES,Decision
from experiments.ray91_data import ROOT,VOCAB,evaluate,generate
from experiments.ray_v91 import Decomposer,CKPT,SEEDS,ARMS


def prompts():
    for a,b in permutations(range(1,5),2):
        x,y = VOCAB[a],VOCAB[b]
        for q in (f"finish exactly one of not ({x}) and {y}",
                  f"place exactly one of anywhere except ({x}) and {y}"):
            yield q,[a,7,b,10]
    for (a,b),texts in zip(MASKS,TEMPLATES):
        for q in texts:
            yield q,[a,b,9]


def apply(mask,values):
    if mask is None:
        return np.full(4,-1)
    return np.array([int(bool(mask&(1<<i))) for i in np.argsort(np.argsort(-np.array(values)))])


def volumes(state):
    return [10*len(v)+4-i for i,v in enumerate(state[:4])]


def cascade(outputs,programs):
    states = json.loads((ROOT/"states.json").read_text())
    # Only the six unambiguous explicitly worded OR prompts.
    indices = [24,25,26,27,28,30]
    truth = [evaluate(programs[i]) for i in indices]
    guesses = [outputs[i][0] for i in indices]
    def decide(state,masks):
        if state is None:
            return np.full((len(masks),4),-1)
        return np.stack([apply(m,volumes(state)) for m in masks])
    rows = []
    for before,gold,pred in states:
        target = decide(gold,truth)
        original = decide(before,truth)
        changed = (target!=original).any(1)
        rows.append([changed,*[(decide(s,m)==target).all(1) for s,m in
                     [(gold,guesses),(pred,guesses),(before,guesses),(pred,truth),(before,truth)]]])
    a = np.array(rows)
    changed = a[:,0]
    stats = dict(scenes=len(rows),unhandled=sum(p is None for b,g,p in states),
                 exact_state=sum(g==p for b,g,p in states)/len(states),changed=int(changed.sum()))
    for i,k in enumerate(("gold_ray","prism_ray","copy_ray","prism_oracle","copy_oracle"),1):
        stats[k] = [float(a[:,i].mean()),float(a[:,i][changed].mean())]
    return stats


@torch.inference_mode()
def run(arm):
    torch.set_num_threads(4)
    CKPT.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    texts,programs = zip(*prompts())
    assert not set(texts).intersection(q for q,_ in generate())
    rng = Random(8401)
    docs = [scene(rng,True) for _ in range(200)]
    rows = [(doc,q,[int(bool(evaluate(p)&(1<<(i-1)))) for i in ranks])
            for doc,names,ranks in docs for q,p in zip(texts,programs)]
    gold = np.array([y for d,q,y in rows]).reshape(200,32,4)
    results,raw = {},[]
    for seed in SEEDS:
        stats = {}
        if arm in ARMS:
            net = Decomposer(arm,seed).restore(seed)
            outputs = net.infer(list(texts))
            assert outputs==[net.infer([q])[0] for q in texts]
            pred = np.array([[[int(bool(m&(1<<(i-1)))) if m is not None else -1 for i in ranks]
                              for m,_ in outputs] for d,n,ranks in docs])
            stats["prism"] = cascade(outputs,programs)
            stats["outputs"] = outputs
            if arm=="parser":
                for k,sl in [("nested",slice(24)),("old",slice(24,32))]:
                    stats[k+"_invalid"] = sum(m is None for m,_ in outputs[sl])
                    stats[k+"_program"] = float(np.mean([tokens==[VOCAB[t] for t in p]
                        for (_,tokens),p in zip(outputs[sl],programs[sl])]))
        else:
            net = Decision(arm).restore(seed)
            values = []
            for i in range(0,len(rows),128):
                ids,x,_ = pack(net.tok,rows[i:i+128],arm)
                values.append(net(torch.from_numpy(ids),torch.from_numpy(x)).numpy())
            pred = np.vstack(values).reshape(200,32,4)>=0
        ok = pred==gold
        data = {}
        for k,sl in [("nested",slice(24)),("old",slice(24,32))]:
            h = ok[:,sl].reshape(200,-1,2,4)
            for name,v in (("accuracy",h.mean((0,2,3))),("exact",h.all(3).mean((0,2))),
                           ("paired",h.all(2).mean((0,2))),("flip",(h[:,:,0]!=h[:,:,1]).mean((0,2)))):
                key = k+"_"+name
                data[key] = v.tolist()
                stats[key] = float(v.mean())
        results[seed] = stats
        raw.append(data)
        print(arm,seed,stats["nested_exact"],stats["old_exact"],flush=True)
    (CKPT/f"{arm}.json").write_text(json.dumps(results,indent=2)+"\n")
    (ROOT/f"{arm}.json").write_text(json.dumps(raw))


def summarize():
    raw = {}
    report = dict(means={},paired={},weights={})
    for arm in ("joint","executor","direct","parser"):
        rows = json.loads((ROOT/f"{arm}.json").read_text())
        raw[arm] = {k:np.mean([s[k] for s in rows],0) for k in rows[0]}
        report["means"][arm] = {k:float(v.mean()) for k,v in raw[arm].items()}
    for arm in ("joint","executor","direct"):
        report["paired"][arm] = {}
        for k,x in raw["parser"].items():
            diff = x-raw[arm][k]
            idx = np.random.default_rng(91).integers(len(x),size=(5000,len(x)))
            report["paired"][arm][k] = [float(diff.mean()),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()]
    for path in CKPT.glob("*.safetensors"):
        report["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    for name in sys.argv[1:] or ("joint","executor","direct","parser","summary"):
        summarize() if name=="summary" else run(name)
