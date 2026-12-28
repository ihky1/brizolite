"""Old binary tasks with the same Yes/No adapter for both four-head models."""
import json
import sys
import torch

from brizolite.binding import groups
from brizolite.composition import generate as lights
from brizolite.criteria import paired
from brizolite.logic61 import generate
from brizolite.semantic import quartets
from experiments.ray81_eval import score
from experiments.v81 import Ray, Generalist, CKPT, SEEDS


def binary_input(row):
    (task,q), = row["questions"].items()
    if q["type"]=="choice":
        prompt = q["criteria"]["yes"].removeprefix("Yes: ")
        assert q["criteria"]["no"]=="No: "+prompt
    else:
        prompt = q["instructions"]
    return (row["state"],prompt),row["gold"][task] in ("true","yes")


def main():
    old = "--baseline" in sys.argv
    torch.set_num_threads(3)
    panels = dict(transfer=list(paired("transfer")),reword=list(paired("reword")),
                  negation=[r for group in quartets(True) for r in group],
                  lamps=list(lights("pairs")),domains=list(generate("transfer")),
                  objects=[r for group in groups(True) for r in group])
    prepared = {key:tuple(zip(*(binary_input(r) for r in rows))) for key,rows in panels.items()}
    result = dict(counts={k:len(v) for k,v in panels.items()},seeds={})
    for seed in SEEDS:
        model = (Ray() if old else Generalist()).restore(seed)
        stats = {}
        for key,(inputs,truth) in prepared.items():
            hits = (score(model,inputs)>=.5)==truth
            stats[key] = float(hits.mean())
            if key=="domains":
                stats["tables"] = float(hits.reshape(-1,4,8).all(axis=1).mean())
            if key=="negation":
                stats["quartets"] = float(hits.reshape(-1,4).all(axis=1).mean())
            if key=="lamps":
                stats["compound"] = float(hits.reshape(-1,4)[:,2:].mean())
        result["seeds"][seed] = stats
        print(seed,stats,flush=True)
    (CKPT/("retention-v8.json" if old else "retention-v81.json")).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
