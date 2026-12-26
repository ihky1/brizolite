"""Fresh atomic probes. Same target and order, with or without two irrelevant facts."""
import json
from itertools import product
from random import Random
from statistics import mean

import torch

from experiments.v63 import BASE, OUT, PATHS, SEEDS, NanoV3, epoch, winner, dataset

TOPICS = {
    "weather": ("coast valley island harbor hill forest","foggy","clear"),
    "food": ("soup pie stew cake pizza bread","hot","cold"),
    "fabric": ("towel sheet blanket curtain rug pillow","wet","dry"),
    "geometry": ("circle square triangle star oval rectangle","shaded","blank"),
}


def probes():
    for topic,(words,yes,no) in TOPICS.items():
        rng = Random("probe63/"+topic)
        pairs = rng.sample(list(product(words.split(),repeat=2)),36)
        for i,(x,y) in enumerate([(a,b) for a,b in pairs if a!=b][:12]):
            u,v = rng.sample([k for k in words.split() if k not in (x,y)],2)
            order = rng.sample([x,y,u,v],4)
            for a,b in product((False,True),repeat=2):
                state = {x:a,y:b,u:i%2,v:(i//2)%2}
                for target in (x,y):
                    for extras in (0,2):
                        text = " ".join(f"The {k} is {yes if state[k] else no}."
                                        for k in order if extras or k in (x,y))
                        q = dict(type="noul",instructions=f"Is this true? the {target} is {yes}.",
                                 criteria={"true":"Yes","false":"No"},open_set=False)
                        yield dict(id=f"{topic}/{i}/{a}/{b}/{target}/{extras}",state=text,
                                   questions={"logic":q},gold={"logic":str(state[target]).lower()})


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    rows = list(probes())
    assert len({r["id"] for r in rows})==768
    assert not {r["state"] for r in rows}.intersection(r["state"] for r in dataset()[0])
    report = {}
    for arm,path in dict(mixed=".ettin",**PATHS).items():
        model = NanoV3("joint",path).eval()
        bank = model.prepare(rows)
        report[arm] = {}
        for seed in SEEDS:
            model.restore((BASE if arm=="mixed" else OUT/arm)/f"joint-{seed}.safetensors")
            pred = epoch(model,bank)
            choices = [winner(pred[r["id"]]["logic"]) for r in rows]
            hits = [choice==r["gold"]["logic"] for choice,r in zip(choices,rows,strict=True)]
            report[arm][seed] = dict(clean=mean(hits[::2]),extra=mean(hits[1::2]),
                flips=mean(a!=b for a,b in zip(choices[::2],choices[1::2])))
            r = rows[0]
            direct = model.predict(r["state"],r["questions"])["logic"]
            assert max(abs(p-pred[r["id"]]["logic"][k]) for k,p in direct.items())<1e-4
        print(arm,report[arm],flush=True)
    (OUT/"probe.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
