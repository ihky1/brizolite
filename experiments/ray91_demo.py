"""Display the learned program and optionally evaluate it on a Prism forecast."""
import argparse
import json
from time import perf_counter
import resource
import sys
import numpy as np
import torch

from experiments.ray9_data import parse
from experiments.ray91_eval import apply,volumes,prompts
from experiments.ray_v91 import Decomposer,SEEDS,CKPT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule",default="finish first or third")
    parser.add_argument("--doc",default="Scores: Anna 9, Mark 7, John 5, Kate 2")
    parser.add_argument("--state",default="rrr,gg,_,y,pp,_,o")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--action")
    modes.add_argument("--speed",action="store_true")
    parser.add_argument("--mode",choices=("direct","parser"),default="parser")
    parser.add_argument("--seed",type=int,choices=SEEDS,default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    net = Decomposer(args.mode,args.seed).restore(args.seed)
    load = (perf_counter()-start)*1000
    if args.speed:
        elapsed = []
        rules = list(prompts())
        for i in range(276):
            q = rules[i%len(rules)][0]
            start = perf_counter()
            names,values = parse(args.doc)
            mask,_ = net.infer([q])[0]
            apply(mask,values)
            if i>=20:
                elapsed.append((perf_counter()-start)*1000)
        data = dict(load_ms=load,ms=np.percentile(elapsed,[50,95]).tolist(),
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024))
        (CKPT/f"speed-{args.mode}-{args.seed}.json").write_text(json.dumps(data,indent=2)+"\n")
        print(data)
        return
    result = {}
    if args.action:
        from experiments.prism10_demo import Search
        from experiments.prism09_demo import Path
        state = ["" if s=="_" else s for s in args.state.split(",")]
        if len(state)!=7 or any(len(s)>4 or set(s)-set("rygopb") for s in state):
            parser.error("Expected seven beakers with 0–4 color codes each")
        paths = Search().batch([[Path(state)]],[args.action])[0][0]
        if not paths:
            parser.error("No Prism forecast")
        result["forecast"] = paths[0].state
        names = ["first","second","third","fourth"]
        values = volumes(paths[0].state)
    else:
        names,values = parse(args.doc)
    mask,tokens = net.infer([args.rule])[0]
    result.update(program=tokens,valid=mask is not None,selected=None if mask is None else
                  [n for n,yes in zip(names,apply(mask,values)) if yes])
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
