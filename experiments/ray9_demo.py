"""Score a four-person table with a predicate such as 'finish first or third'."""
import argparse
import json
import resource
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.ray_v9 import ARMS,CKPT,Decision,SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=ARMS,default="executor")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=17)
    parser.add_argument("--doc",default="Scores: Anna 9, Mark 7, John 5, Kate 2")
    parser.add_argument("--rule",default="finish second")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--speed",action="store_true")
    modes.add_argument("--explicit-or",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    net = Decision(args.arm).restore(args.seed)
    result = dict(load_ms=(perf_counter()-start)*1000)
    if args.explicit_or:
        from experiments.ray9_or import split
        parts = split(args.rule)
        if not parts:
            parser.error("Expected an explicit pair such as 'finish first or third'")
        a,b = [net.score(args.doc,q) for q in parts]
        print(json.dumps(dict(parts=parts,selected=[n for n,v in a["scores"].items()
              if max(v,b["scores"][n])>=.5],consistent=a["consistent"] and b["consistent"]),indent=2))
        return
    if not args.speed:
        print(json.dumps(net.score(args.doc,args.rule),indent=2))
        return
    from experiments.ray9_eval import scenarios
    rows = list(scenarios())
    for check in (False,True):
        times = []
        for i in range(276):
            d,q,_ = rows[i*17%len(rows)]
            start = perf_counter()
            net.score(d,q,check)
            if i>=20:
                times.append(1000*(perf_counter()-start))
        result["checked" if check else "single"] = np.percentile(times,[50,95]).tolist()
    result["rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    print(result)
    (CKPT/f"speed-{args.arm}-{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
