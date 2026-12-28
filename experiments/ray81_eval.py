"""Re-run v8 and v8.1 with the same token windows and the same candidate list."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from brizolite.language65 import examples
from brizolite.transfer66 import examples as transfer
from experiments.ray8_eval import DATA, binary, intervals, ndcg, retrieval
from experiments.ray8_external import validation
from experiments.ray81_data import ROOT
from experiments.v8 import Ray, SEEDS
from experiments.v81 import Generalist, CKPT


def score(model,pairs,task="classification"):
    values = []
    for i in range(0,len(pairs),48):
        docs,qs = zip(*pairs[i:i+48])
        values.extend(model.score(list(docs),list(qs),task))
    return np.array(values)


def scifact(model,candidates):
    rows = [r for group,_,_ in candidates for r in group]
    preds = iter(score(model,rows,"ranking"))
    result = []
    for group,gold,n in candidates:
        values = [next(preds) for _ in group]
        order = sorted(range(len(group)),key=values.__getitem__,reverse=True)
        result.append(ndcg([gold[i] for i in order],n))
    return result


def run(baseline):
    torch.set_num_threads(4)
    name = "v8" if baseline else "v81"
    data = (DATA/"boolq.jsonl").read_bytes()
    archive = DATA/"scifact.zip"
    ref = json.loads(Path("checkpoints/prism-v0.10/ray.json").read_text())
    assert sha256(data).hexdigest()==ref["boolq_digest"]
    assert sha256(archive.read_bytes()).hexdigest()==ref["scifact_digest"]
    questions = [json.loads(x) for x in data.splitlines()]
    pairs = [(r["passage"],r["question"]+"?") for r in questions]
    y = np.array([r["label"] for r in questions],dtype=bool)
    candidates = list(retrieval(archive))
    bm25 = [ndcg(matches,n) for _,matches,n in candidates]
    rte,copa = validation("RTE"),validation("COPA")
    panels = {"retention":list(examples("test")),"new_rules":list(transfer(True))}
    report = dict(majority=float(y.mean()),bm25=float(np.mean(bm25)),seeds={})
    raw = {k:[] for k in ("boolq","ndcg10","rte","copa",*panels)}
    for seed in SEEDS:
        model = (Ray() if baseline else Generalist()).restore(seed)
        probs = score(model,pairs)
        stats = binary(probs,y)
        if not baseline:
            temp = model.temperature
            model.temperature = 1.
            unscaled = score(model,pairs)
            model.temperature = temp
            assert np.array_equal(probs>=.5,unscaled>=.5)
            stats.update(temperature=temp,unscaled=binary(unscaled,y))
        raw["boolq"].append(((probs>=.5)==y).tolist())
        ranks = scifact(model,candidates)
        raw["ndcg10"].append(ranks)
        stats["ndcg10"] = float(np.mean(ranks))
        entail = score(model,[(r["premise"],"Does the text imply this? "+r["hypothesis"]) for r in rte])
        raw["rte"].append(((entail>=.5)==[r["label"]=="entailment" for r in rte]).tolist())
        choices = score(model,[(r["premise"],"Which is the more likely "+r["question"]+"? Candidate: "+r[k])
                               for r in copa for k in ("choice1","choice2")],"choice").reshape(-1,2)
        raw["copa"].append((choices.argmax(1)==[r["label"] for r in copa]).tolist())
        for key in ("rte","copa"):
            stats[key] = float(np.mean(raw[key][-1]))
        for key,rows in panels.items():
            assert all(a["source"]==b["source"] for a,b in zip(rows[::2],rows[1::2]))
            pred = score(model,[(r["state"],r["questions"]["logic"]["instructions"]) for r in rows])>=.5
            ok = pred==[r["gold"]["logic"]=="true" for r in rows]
            raw[key].append(ok.tolist())
            stats[key] = dict(accuracy=float(ok.mean()),both=float(ok.reshape(-1,2).all(1).mean()),
                              flip=float((pred[::2]!=pred[1::2]).mean()))
        print(name,seed,stats,flush=True)
        report["seeds"][seed] = stats
    (ROOT/f"{name}.json").write_text(json.dumps(raw))
    (CKPT/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")
    if not baseline:
        old = json.loads((ROOT/"v8.json").read_text())
        delta = {k:intervals(v,old[k],k in panels) for k,v in raw.items()}
        delta["vs_bm25"] = intervals(raw["ndcg10"],[bm25]*3)
        (CKPT/"paired.json").write_text(json.dumps(delta,indent=2)+"\n")


if __name__=="__main__":
    run("--baseline" in sys.argv)
