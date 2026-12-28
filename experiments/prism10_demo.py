"""Rescore only legal actions. Confirm a change of history with the second output."""
import argparse
from math import log

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from experiments.prism08_data import ABSTAIN, history, inventory
from experiments.prism09_demo import Path, advance, load
from experiments.vprism10 import CKPT, Verify, logits, options


class Search:
    def __init__(self,cache=False):
        self.model = load("expanded").model
        self.head = Verify().eval()
        self.head.load_state_dict(load_file(CKPT/"verify.safetensors"))
        self.cache = {} if cache else None

    @torch.no_grad()
    def batch(self,groups,texts,mode="full"):
        cache = {} if self.cache is None else self.cache
        keys = [(tuple(p.state),p.past,text) for paths,text in zip(groups,texts,strict=True) for p in paths]
        missing = list(dict.fromkeys(k for k in keys if k not in cache))
        for i in range(0,len(missing),64):
            chunk = missing[i:i+64]
            rows = [dict(objects=inventory(s),past=p,text=t) for s,p,t in chunk]
            cache.update(zip(chunk,logits(self.model,rows),strict=True))
        offset = 0
        outputs = []
        for paths,text in zip(groups,texts):
            scores = [cache[k] for k in keys[offset:offset+len(paths)]]
            offset += len(paths)
            outputs.append(self.select(paths,text,scores,mode))
        return outputs

    def select(self,paths,text,scores,mode):
        raw = advance(paths,scores,text)
        if mode=="v09" or raw[3]:
            return raw
        pool = []
        for rank,(p,score) in enumerate(zip(paths,scores,strict=True)):
            if max(range(16),key=score[0].__getitem__) == ABSTAIN:
                continue
            for lp,act,nxt,feat in options(p.state,text,score):
                pool.append((p.score+lp,rank,act,nxt,feat))
        pred = self.head(torch.tensor([r[4] for r in pool],dtype=torch.float32))
        verification = F.logsigmoid(pred).tolist()
        ranked = []
        for (total,rank,act,nxt,_),(correct,prior) in zip(pool,verification,strict=True):
            if mode=="full" and rank and prior<log(.5):
                continue
            score = total + .25*correct
            if mode=="full" and rank:
                score += .5*prior
            ranked.append((score,rank,act,nxt))
        if not ranked:
            return [],None,raw[2],"Please clarify the previous action."
        ranked.sort(key=lambda r:-r[0])
        return ([Path(s,history(text,a),v) for v,_,a,s in ranked[:4]],
                ranked[0][1],raw[2],None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["full","v09","verify"],default="full")
    parser.add_argument("instructions",nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    search = Search()
    paths = [Path(["rrr","gg","","y","rr","","o"])]
    for text in args.instructions or ["Remove one from the first beaker.","Remove one unit from it."]:
        new,rank,_,question = search.batch([paths],[text],args.mode)[0]
        if question:
            print(question)
            continue
        if rank:
            print("Revised previous state",paths[rank].state)
        paths = new
        print(paths[0].past,paths[0].state)


if __name__=="__main__":
    main()
