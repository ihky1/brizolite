"""Paired semantic tests. Each row represents a distinct rule phrase."""
import json
from itertools import permutations
from hashlib import sha256
import numpy as np
import torch

from experiments.ray91_eval import prompts,apply
from experiments.ray91_data import evaluate,VOCAB,generate as previous
from experiments.ray92_data import generate,render
from experiments.ray_v91 import Decomposer as Old
from experiments.ray_v92 import Decomposer,CKPT,SEEDS


def panels():
    rows = list(prompts())
    yield "nested",rows[:24]
    yield "old",rows[24:]
    for depth in (3,4):
        rows = []
        for a,b,c in permutations(range(1,5),3):
            p = [a,7,b,10,c,7,8] if depth==3 else [a,7,7,b,10,c,7,8]
            for i in (0,1):
                rows.append(("finish "+render(p,i),p))
        yield f"depth{depth}",rows
    for name,prefix in [("products","By descending price, select products that rank "),
                        ("documents","By relevance, select documents that rank "),
                        ("game","By remaining health, select units that rank ")]:
        yield name,[(prefix+q.split(" ",1)[1],p) for q,p in prompts()]


def measure(net,rows,raw=False):
    texts,codes = zip(*rows)
    out = net.infer(list(texts),False) if raw else net.infer(list(texts))
    masks = np.array([m if m is not None else -1 for m,t in out])
    gold = np.array([evaluate(p) for p in codes])
    ok = masks==gold
    hits = np.stack([(masks>=0)&((masks&bit)==(gold&bit)) for bit in (1,2,4,8)],1)
    programs = [tokens==[VOCAB[t] for t in p] for (_,tokens),p in zip(out,codes)]
    return dict(exact=float(ok.mean()),accuracy=float(hits.mean()),program=float(np.mean(programs)),
                paired=float((ok[::2]&ok[1::2]).mean()),flip=float((masks[::2]!=masks[1::2]).mean()),
                invalid=int((masks<0).sum()),masks=masks.tolist(),correct=ok.tolist())


def stats(rows):
    a = np.array([r["exact"] for r in rows])
    masks = np.array([r["masks"] for r in rows])
    return dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),agreement=float(((masks==masks[0]).all(0)&(masks[0]>=0)).mean()),
                **{k:float(np.mean([r[k] for r in rows])) for k in ("accuracy","paired","program","flip","invalid")})


def main():
    torch.set_num_threads(3)
    sets = dict(panels())
    report = dict(panels={},weights={},overlap={})
    for name,gen in [("v91",previous),("v92",generate)]:
        seen = {q for q,p in gen()}
        report["overlap"][name] = {k:sum(q in seen for q,p in rows) for k,rows in sets.items()}
        assert not any(report["overlap"][name].values())
    for arm in ("v91","raw","v92"):
        runs = {}
        for seed in SEEDS:
            net = (Old if arm=="v91" else Decomposer)("parser",seed).restore(seed)
            runs[seed] = {k:measure(net,rows,arm=="raw") for k,rows in sets.items()}
        (CKPT/f"{arm}.json").write_text(json.dumps(runs,indent=2)+"\n")
        for k in sets:
            rows = [r[k] for r in runs.values()]
            panel = report["panels"].setdefault(k,{})
            panel[arm] = stats(rows)
            panel[arm]["scores"] = [r["exact"] for r in rows]
            panel[arm]["hits"] = np.mean([r["correct"] for r in rows],0)
    for k,p in report["panels"].items():
        diff = (p["v92"]["hits"]-p["v91"]["hits"]).reshape(-1,2).mean(1)
        draws = np.random.default_rng(92).choice(diff,(5000,len(diff))).mean(1)
        p["delta"] = [float(diff.mean()),*np.quantile(draws,[.025,.975]).tolist()]
        for arm in ("v91","raw","v92"):
            del p[arm]["hits"]
        print(k,p["v91"]["scores"],p["v92"]["scores"],p["delta"])
    for path in CKPT.glob("*.safetensors"):
        report["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
