"""Generate executable commands and plausible alternate histories without test labels."""
import json
from random import Random

from experiments.prism08_data import ROOT, ORD, event, history, volumes
from experiments.prism09_demo import legal


def synthetic(seed, count, length, game=False):
    rng = Random(seed)
    for _ in range(count):
        state = ["".join(rng.choices("rygop",k=rng.randint(3,4))) for _ in ORD]
        scene = dict(initial_env=encode(state),utterances=[])
        for _ in range(length):
            choices = list(legal(state))
            moves = [pair for pair in choices if pair[0][0]<2]
            singles = [pair for pair in choices if pair[0][0]==6]
            # Reserve enough material to finish even without another transfer.
            remaining = length-len(scene["utterances"])
            valid = [pair for pair in choices if sum(map(len,pair[1])) >= remaining-1]
            pool = moves if moves and rng.random()<.48 else valid or singles
            if not pool:
                break
            (op,i,j),state = rng.choice(pool)
            src,dst = ORD[i],ORD[j]
            unit,slot = ("crystal","slot") if game else ("item","crate")
            if op < 2:
                text = f"Move everything from the {src} {slot} to the {dst} {slot}."
            elif op==13:
                text = f"Fuse the contents of the {src} {slot}." if game else f"Mix everything in the {src} {slot}."
            else:
                n = {6:1,7:2,11:3,12:4}[op]
                verb = "Spend" if game else "Remove"
                text = f"{verb} {n} {unit}{'s' if n>1 else ''} from the {src} {slot}."
            scene["utterances"].append(dict(instruction=text,after_env=encode(state)))
        if len(scene["utterances"]) != length:
            raise ValueError("Insufficient starting material")
        yield scene


def encode(state):
    return " ".join(f"{i+1}:{s or '_'}" for i,s in enumerate(state))


def training():
    rng = Random(17)
    sources = [("human",json.loads((ROOT/"train.json").read_text())),
               ("warehouse",synthetic(101,1250,20))]
    for source, scenes in sources:
        for scene in scenes:
            state = volumes(scene["initial_env"])
            past = ""
            alternate = None
            for u in scene["utterances"]:
                text = u["instruction"].strip()
                after = volumes(u["after_env"])
                act = event(state,after)
                yield source,state,past,text,after,True
                if alternate:
                    yield source,*alternate,text,after,False
                others = [(nxt,history(text,a)) for a,nxt in legal(state) if nxt != after]
                alternate = rng.choice(others) if others else None
                past = history(text,act)
                state = after
