"""Finite four-slot worlds, deterministic exhaustive pretraining and balanced transfer."""
import gzip
import json
from itertools import product, permutations
from pathlib import Path
from random import Random

# World name, slot names, dynamics
WORLDS = (
    ("Warehouse boxes", "east west north south", "stock"),
    ("Library books", "fiction history science art", "stock"),
    ("Bike rentals", "park lake station market", "stock"),
    ("Game coins", "red blue gold silver", "stock"),
    ("Studio volume", "vocals drums bass guitar", "control"),
    ("Lighting brightness", "hall kitchen bedroom office", "control"),
    ("Fan speed", "attic lobby basement garage", "control"),
    ("Camera zoom", "front back left right", "control"),
    ("Depot crates", "Rome Paris London Berlin", "stock"),
    ("Cafe cups", "bar sink counter shelf", "stock"),
    ("Stage intensity", "spot flood rim fill", "control"),
    ("Robot power", "arm wrist grip motor", "control"),
)
STATES = list(product(range(8), repeat=4))
PAIRS = list(permutations(range(4), 2))
MOVES = [("move", i, j, n) for i,j in PAIRS for n in range(1,5)]
ADJUST = [(op,i,i,n) for op in ("add","remove") for i in range(4) for n in (1,2)]
ACTIONS = {
    "stock": MOVES + ADJUST,
    "control": [("set", i,i,n) for i in range(4) for n in range(8)]
               + [(op,i,j,0) for op in ("copy","max") for i,j in PAIRS]
               + [(op,i,i,1) for op in ("add","remove") for i in range(4)],
    "novel": [("all",i,j,0) for i,j in PAIRS],
}
QUESTION = {"change":dict(type="noul", instructions="Will this request change the state?",
                          criteria={"true":"Yes","false":"No"}, open_set=False)}


def transition(state, action):
    op, i, j, n = action
    out = list(state)
    if op in ("move", "all"):
        amount = state[i] if op == "all" else n
        out[i] -= amount
        out[j] += amount
    elif op in ("add","remove"):
        out[i] += n if op == "add" else -n
    elif op == "set":
        out[i] = n
    elif op == "copy":
        out[j] = state[i]
    elif op == "max":
        out[j] = max(state[i], state[j])
    else:
        raise ValueError(op)
    return tuple(out) if min(out) >= 0 and max(out) <= 7 else state


def state_text(world, state):
    title, names, _ = WORLDS[world]
    return title + " (0-7): " + ", ".join(f"{key} {v}" for key,v in zip(names.split(),state)) + "."


def command(world, action, alternate=False):
    op, i, j, n = action
    names = WORLDS[world][1].split()
    a, b = names[i], names[j]
    return {
        "move":(f"Move {n} from {a} to {b}.", f"Send {n} to {b} from {a}."),
        "all":(f"Move everything from {a} to {b}.", f"Send the entire contents of {a} to {b}."),
        "add":(f"Add {n} to {a}.", f"Increase {a} by {n}."),
        "remove":(f"Remove {n} from {a}.", f"Reduce {a} by {n}."),
        "set":(f"Set {a} to {n}.", f"Make {a} equal to {n}."),
        "copy":(f"Copy {a} to {b}.", f"Make {b} match {a}."),
        "max":(f"Raise {b} to at least {a}.", f"Use the higher of {a} and {b} for {b}."),
    }[op][alternate]


def tables(kind):
    return [[transition(s,a) for a in ACTIONS[kind]] for s in STATES]


def export(root):
    root.mkdir(exist_ok=True, parents=True)
    for kind in ("stock","control"):
        targets = tables(kind)
        for w, (_, names, k) in enumerate(WORLDS[:8]):
            if kind != k:
                continue
            texts = [command(w,a) for a in ACTIONS[k]]
            with gzip.GzipFile(str(root/f"world-{w}.jsonl.gz"), "wb", compresslevel=2, mtime=0) as f:
                for s, row in zip(STATES, targets):
                    prefix = state_text(w,s)
                    for text, t in zip(texts,row):
                        f.write((json.dumps([prefix,text,t], separators=(",",":"))+"\n").encode())


def adaptation(kind, seed, test=False, alternate=False):
    # Same state, two actions with opposite outcomes. No shared states across splits.
    rng = Random(f"test/{kind}" if test else f"train/{kind}/{seed}")
    worlds = (10,11) if kind == "control" else (8,9)
    pools = []
    for w in worlds:
        states = STATES.copy()
        Random(f"split/{w}").shuffle(states)
        pool = states[:2048] if test else states[2048:]
        rng.shuffle(pool)
        pools.append(pool)
    rows = []
    for i in range(256 if test else 128):
        for w, pool in zip(worlds,pools):
            while True:
                s = pool.pop()
                groups = [[],[]]
                for a in ACTIONS[kind]:
                    groups[int(s != transition(s,a))].append(a)
                if all(groups):
                    break
            for active in (True,False):
                a = rng.choice(groups[active])
                text = state_text(w,s)+" "+command(w,a,alternate)
                rows.append((text, QUESTION, active, None, None))
    return rows


if __name__ == "__main__":
    export(Path("data/prism-v03"))
