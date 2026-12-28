"""Rank four objects by a supplied numeric property, or compare three Prism forecasts."""
import argparse
import json
import resource
import sys
from time import perf_counter
import numpy as np
import torch

from experiments.ray92_eval import Decomposer,CKPT,SEEDS,apply,prompts

DOMAINS = dict(products=("By descending price, select products that rank ",dict(phone=700,tablet=500,watch=200,laptop=950)),
               documents=("By relevance, select documents that rank ",dict(guide=.85,manual=.9,faq=.5,notes=.2)),
               game=("By remaining health, select units that rank ",dict(archer=20,knight=90,mage=40,scout=55)))


def select(net,domain,objects,rule,full_text=False):
    if len(objects)!=4 or len(set(objects.values()))!=4 or not np.isfinite(list(objects.values())).all():
        raise ValueError("Provide four distinct finite numeric properties")
    mask,tokens = net.infer([(DOMAINS[domain][0] if full_text else "finish ")+rule])[0]
    return dict(program=tokens,selected=None if mask is None else
                [k for k,y in zip(objects,apply(mask,list(objects.values()))) if y])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=17)
    parser.add_argument("--rule",default="first or third")
    parser.add_argument("--domain",choices=DOMAINS,default="products")
    parser.add_argument("--full-text",action="store_true",help="Include the domain prefix in the model input")
    parser.add_argument("--objects",type=json.loads)
    parser.add_argument("--target",type=int,choices=range(1,5),default=1)
    parser.add_argument("--state",default="rrr,gg,_,y,pp,_,o")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--actions",nargs=3)
    mode.add_argument("--speed",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    net = Decomposer("parser",args.seed).restore(args.seed)
    load = (perf_counter()-start)*1000
    if args.speed:
        elapsed = []
        rules = list(prompts())
        for i in range(276):
            q = rules[i%len(rules)][0]
            start = perf_counter()
            from experiments.ray9_data import parse
            names,values = parse("Scores: Anna 9, Mark 7, John 5, Kate 2")
            mask,_ = net.infer([q])[0]
            apply(mask,values)
            if i>=20:
                elapsed.append((perf_counter()-start)*1000)
        data = dict(load_ms=load,ms=np.percentile(elapsed,[50,95]).tolist(),
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024))
        (CKPT/f"speed-parser-{args.seed}.json").write_text(json.dumps(data,indent=2)+"\n")
        print(data)
        return
    if args.actions:
        from experiments.ray92_plan import Search,choose,forecast
        s = ["" if t=="_" else t for t in args.state.split(",")]
        if len(s)!=7 or any(len(t)>4 or set(t)-set("rygopb") for t in s):
            parser.error("Provide seven beakers")
        future = forecast(Search(),[s]*3,args.actions)
        mask,tokens = net.infer(["finish "+args.rule])[0]
        idx = choose(future,mask,args.target-1)
        from experiments.ray91_eval import volumes
        matched = future[idx] is not None and bool(apply(mask,volumes(future[idx]))[args.target-1])
        out = dict(program=tokens,forecasts=future,selected=args.actions[idx] if matched else None)
    else:
        out = select(net,args.domain,args.objects if args.objects is not None else DOMAINS[args.domain][1],args.rule,args.full_text)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
