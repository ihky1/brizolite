"""Post-hoc sensitivity probes. Canonicalization uses the known task, never action labels."""
import json
import re
import torch
import numpy as np
from experiments.ray95_data import NUM, ROOT, human, generate, norm
from experiments.ray_v95 import Hybrid, SEEDS, CKPT, evaluate
from experiments.ray_v94 import Decomposer


def transform(q,kind):
    if kind=="raw":
        return q
    def number(m):
        return NUM[NUM.index(m.group().lower())%4]
    text = re.sub(r"\b(1st|2nd|3rd|4th)\b",number,q,flags=re.I)
    if kind=="spelling":
        return text
    positions = [t for t in norm(text).split() if t in NUM]
    assert len(positions)==2
    a,b = positions
    if kind=="swap":
        return f"Swap the {a} and {b} figures."
    if kind=="pour":
        return f"Pour the {a} beaker into the {b} beaker."
    return f"finish {a} or {b}"


def main():
    torch.set_num_threads(1)
    rows = dict(human(ROOT/"test.json",{norm(q) for q,p in generate()}))["swap"]
    report = dict(n=len(rows),changed=sum(q!=transform(q,"spelling") for q,p in rows))
    for arm in ("parser","hybrid"):
        results = report[arm] = {}
        for seed in SEEDS:
            net = (Hybrid if arm=="hybrid" else Decomposer)(arm,seed).restore(seed)
            for name in ("raw","spelling","swap","pour","canonical"):
                texts = [transform(q,name) for q,p in rows]
                masks = [m for i in range(0,len(rows),64) for m,_ in net.infer(texts[i:i+64])]
                hits = [m==evaluate(p) for m,(_,p) in zip(masks,rows,strict=True)]
                results.setdefault(name,[]).append(float(np.mean(hits)))
        print(arm,{k:np.mean(v).item() for k,v in results.items()})
    (CKPT/"probe.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
