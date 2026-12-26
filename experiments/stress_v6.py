"""Post-hoc probe: change only the two irrelevant lights, keep target labels."""
import json
from statistics import mean

import torch

from experiments.eval_v6 import OUT, SEEDS, VERSIONS, generate, NanoV3, epoch, winner


def mutations():
    rows = list(generate("pairs"))
    for group in zip(*[iter(rows)]*4,strict=True):
        targets = group[0]["pair"]
        for row in group[2:]:
            yield row
            for value in ("off","on"):
                parts = row["state"][:-1].split(". ")
                text = ". ".join(p if p.split()[1] in targets else p.rsplit(" ",1)[0]+" "+value
                                 for p in parts)+"."
                yield dict(row,state=text,id=row["id"]+"/"+value)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    results = {}
    rows = list(mutations())
    for kind in ("reader","joint"):
        model = NanoV3(kind,".ettin")
        bank = model.prepare(rows)
        results[kind] = {}
        for arm,folder in VERSIONS.items():
            runs = results[kind][arm] = {}
            for seed in SEEDS:
                pred = epoch(model.restore(folder/f"{kind}-{seed}.safetensors"),bank)
                choices = [winner(pred[r["id"]]["logic"]) for r in rows]
                hits = [c==r["gold"]["logic"] for c,r in zip(choices,rows)]
                runs[seed] = dict(original=mean(hits[::3]), off=mean(hits[1::3]), on=mean(hits[2::3]),
                                  robust=mean(all(hits[i:i+3]) for i in range(0,len(rows),3)),
                                  flip=mean(a!=b for a,b in zip(choices[1::3],choices[2::3])),
                                  shortcut=mean(c==("false" if i%2==0 else "true")
                                                for i,c in enumerate(choices[::3])))
            print(kind,arm,{k:round(mean(r[k] for r in runs.values()),4) for k in runs[17]},flush=True)
    (OUT/"stress.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
