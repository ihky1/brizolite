"""Experimental, local Ray inference. Prism is optional and only checks Alchemy actions."""
import argparse
import json
from itertools import chain
from random import Random

import torch

from experiments.ray8_data import action_text
from experiments.v8 import Ray, CKPT, SEEDS


def choose(ray,doc,question,options):
    if len(set(options))<2 or len(set(options))!=len(options):
        raise ValueError("Provide at least two distinct choices")
    scores = ray.score([doc]*len(options),[question+" Candidate: "+o for o in options],"choice")
    return dict(zip(options,scores))


def decisions(ray,prism,states,texts):
    from experiments.prism09_demo import Path, legal
    pools = [list(legal(s)) for s in states]
    queries = []
    for state,text,pool in zip(states,texts,pools,strict=True):
        for act,_ in pool:
            doc,candidate = action_text(state,act)
            queries.append((doc,text+" "+candidate))
    scores = iter(chain.from_iterable(
        ray.score(*map(list,zip(*queries[i:i+48])),"verification") for i in range(0,len(queries),48)))
    checks = prism.batch([[Path(s)] for s in states],texts)
    for pool,(paths,_,_,_) in zip(pools,checks,strict=True):
        selected = max([(next(scores),result) for _,result in pool],key=lambda p:p[0],default=(0,None))[1]
        proposed = paths[0].state if paths else None
        yield dict(ray=selected,prism=proposed,verified=selected if selected==proposed else None)


def evaluate(ray,prism):
    from experiments.prism08_data import ROOT, volumes
    scores = dict(n=0,ray=0,prism=0,accepted=0,verified=0)
    scenes = json.loads((ROOT/"test.json").read_text())
    for i in range(0,len(scenes),32):
        chunk = scenes[i:i+32]
        states = [volumes(s["initial_env"]) for s in chunk]
        commands = [s["utterances"][0] for s in chunk]
        for out,u in zip(decisions(ray,prism,states,[r["instruction"] for r in commands]),commands,strict=True):
            scores["n"] += 1
            scores["accepted"] += out["verified"] is not None
            for key in out:
                scores[key] += out[key]==volumes(u["after_env"])
    return scores


def choice_test(ray):
    rng = Random(80)
    texts,qs,y = [],[],[]
    for _ in range(512):
        names = rng.sample("Lina Sol Ian Kim Erin Quinn Jess Tom".split(),4)
        colors = rng.sample("orange white yellow purple black blue green red".split(),4)
        desc = ". ".join(f"{p} has a {v} token" for p,v in zip(names,colors))+"."
        pos = rng.randrange(4)
        for color in colors:
            texts.append(desc)
            qs.append(f"Which token does {names[pos]} have? Candidate: {color}")
        y.append(pos)
    values = [v for i in range(0,len(qs),32) for v in ray.score(texts[i:i+32],qs[i:i+32],"choice")]
    return dict(n=len(y),correct=sum(j==max(range(4),key=values[4*i:4*i+4].__getitem__) for i,j in enumerate(y)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=17)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v84",action="store_true",help="Use Ray v8.4 Rule Understanding")
    versions.add_argument("--v83",action="store_true",help="Use Ray v8.3 Semantic Transfer")
    parser.add_argument("--bm25-order",action="store_true",help="Fuse input BM25 ranks with Ray ranks")
    versions.add_argument("--v82",choices=("control","prism"),help="Use Ray v8.2 Skill Preservation")
    versions.add_argument("--v81",action="store_true",help="Use Ray v8.1 Generalization")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--action")
    parser.add_argument("--state",default="rrr,gg,_,y,pp,_,o")
    parser.add_argument("--rank",nargs="+",help="Candidate documents")
    parser.add_argument("--choices",nargs="+")
    parser.add_argument("--question",default="Which token does Max have?")
    parser.add_argument("--text",default="Ada has a red token. Max has a blue token.")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.bm25_order and (not args.rank or args.action or args.check):
        parser.error("--bm25-order requires --rank with candidates in BM25 order")
    if args.v84:
        from experiments.v84 import Rules, CKPT as dest
        ray = Rules().restore(args.seed)
    elif args.v83:
        from experiments.v83 import Semantic, CKPT as dest
        ray = Semantic().restore(args.seed)
    elif args.v82:
        from experiments.v82 import Preserved, CKPT as dest
        ray = Preserved().restore(args.seed,args.v82)
    elif args.v81:
        from experiments.v81 import Generalist, CKPT as dest
        ray = Generalist().restore(args.seed)
    else:
        dest = CKPT
        ray = Ray().restore(args.seed)
    if args.check or args.action:
        from experiments.prism10_demo import Search
        prism = Search()
        if args.check:
            out = dict(seed=args.seed,alchemy=evaluate(ray,prism),choice=choice_test(ray))
            prefix = f"{args.v82}-" if args.v82 else ""
            (dest/f"check-{prefix}{args.seed}.json").write_text(json.dumps(out,indent=2)+"\n")
        else:
            state = ["" if s=="_" else s for s in args.state.split(",")]
            if len(state)!=7 or any(len(s)>4 or set(s)-set("rygopb") for s in state):
                parser.error("Expected seven beakers with 0–4 color codes each.")
            out = next(decisions(ray,prism,[state],[args.action]))
    elif args.rank:
        scores = ray.score(args.rank,["Is this relevant to the claim: "+args.question]*len(args.rank),"ranking")
        if args.bm25_order:
            from experiments.ray83_eval import fuse
            out = [dict(document=args.rank[i],ray_score=scores[i],bm25_rank=int(i)+1) for i in fuse(scores)]
        else:
            out = sorted(zip(args.rank,scores),key=lambda p:-p[1])
    elif args.choices:
        out = choose(ray,args.text,args.question,args.choices)
    else:
        out = dict(yes=ray.score([args.text],[args.question])[0])
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
