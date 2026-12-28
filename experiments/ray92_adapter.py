"""Exploratory application adapter. Keep the predicate separate from domain metadata."""
import json
from itertools import permutations
import torch

from experiments.ray92_demo import DOMAINS
from experiments.ray92_eval import prompts,Old,Decomposer,SEEDS,CKPT,evaluate,apply


def main():
    torch.set_num_threads(3)
    rules = list(prompts())
    report = {}
    for arm,cls in [("v91",Old),("v92",Decomposer)]:
        report[arm] = {}
        for seed in SEEDS:
            net = cls("parser",seed).restore(seed)
            outputs = net.infer(["finish "+q.split(" ",1)[1] for q,p in rules])
            stats = {}
            for name,(_,items) in DOMAINS.items():
                hits = []
                for values in permutations(items.values()):
                    for (_,code),(mask,_) in zip(rules,outputs):
                        hits.append(bool((apply(mask,values)==apply(evaluate(code),values)).all()))
                stats[name] = sum(hits)/len(hits)
            report[arm][seed] = stats
    print(report)
    (CKPT/"adapter.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
