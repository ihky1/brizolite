"""Paired bootstrap by full scenario, not by individual command."""
import json
import numpy as np
from experiments.prism08_data import ROOT, COMMON
from experiments.vprism08 import CKPT, OUT


def main():
    rows = json.loads((ROOT/"ground.json").read_text())
    seen = {r["text"].lower() for r in rows["train"]}
    test = rows["test"]
    human = [i for i,r in enumerate(test) if r["kind"]=="alchemy"]
    overlap = [i for i in human if test[i]["label"][0] in COMMON]
    cold = [i for i in human if test[i]["text"].lower() not in seen]
    old = json.loads((ROOT/"legacy_preds.json").read_text())
    hits = {"v07":dict(zip(overlap,old,strict=True))}
    for name in ("frozen","tuned"):
        preds = json.loads((OUT/f"{name}.json").read_text())
        hits[name] = {i:(None if p["bad"] else p["pred"]) for i,p in enumerate(preds)}
    result = {}
    for key,ids in (("all",human),("compatible",overlap),("accepted_v07",[i for i in overlap if hits["v07"][i]]),
                    ("unseen_text",cold)):
        group = {name:i for i,name in enumerate(sorted({test[j]["id"] for j in ids}))}
        cluster = np.array([group[test[i]["id"]] for i in ids])
        sizes = np.bincount(cluster)
        stats = {"count":len(ids),"scenarios":len(group)}
        counts = {}
        for arm,pred in hits.items():
            if not all(i in pred for i in ids):
                continue
            right = np.array([test[i]["label"]==pred[i] for i in ids])
            counts[arm] = np.bincount(cluster,weights=right)
            stats[arm] = float(right.mean())
        indices = np.random.default_rng(17).integers(len(group),size=(5000,len(group)))
        for arm in counts:
            if arm!="tuned":
                delta = (counts["tuned"]-counts[arm])[indices].sum(1)/sizes[indices].sum(1)
                stats["vs_"+arm] = np.quantile(delta,[.025,.975]).tolist()
        result[key] = stats
    print(result)
    (CKPT/"paired.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
