"""Exploratory extension of the cascade to all prompts with paired scene uncertainty."""
import json
import numpy as np
from experiments.ray91_eval import prompts,volumes,ROOT,CKPT,evaluate,apply


def main():
    states = json.loads((ROOT/"states.json").read_text())
    programs = [p for _,p in prompts()]
    gold = np.array([evaluate(p) for p in programs])
    lookup = np.array([apply(mask,[4,3,2,1]) for mask in range(16)])
    ranks = np.array([[np.argsort(np.argsort(-np.array(volumes(s)))) if s else [0]*4
                       for s in row] for row in states])
    missing = np.array([s is None for b,g,s in states])
    def select(m,i):
        return lookup[m][:,ranks[:,i]].transpose(1,0,2)
    target = select(gold,1)
    changed = (select(gold,0)!=target).any(2)
    result = {}
    idx = np.random.default_rng(91).integers(len(states),size=(5000,len(states)))
    for mode in ("parser","direct"):
        runs = json.loads((CKPT/f"{mode}.json").read_text())
        data = []
        for run in runs.values():
            masks = [m for m,t in run["outputs"]]
            assert None not in masks
            matches = np.stack([(select(masks,i)==target).all(2) for i in range(3)])
            matches[2,missing] = False
            data.append(matches)
        result[mode] = {}
        for key,sl in (("explicit",[24,25,26,27,28,30]),("old",slice(24,32)),("nested",slice(24))):
            a = np.mean(data,axis=0)[:,:,sl]
            diff = (a[2]-a[0]).mean(1)
            result[mode][key] = dict(copy_gold_prism=a.mean((1,2)).tolist(),
                changed=int(changed[:,sl].sum()),on_changed=a[:,changed[:,sl]].mean(1).tolist(),
                delta=[float(diff.mean()),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()])
    (CKPT/"cascade.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["parser"])


if __name__=="__main__":
    main()
