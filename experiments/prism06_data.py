"""Named inventories, exact-reference binding and paired training trajectories."""
import re
from collections import defaultdict
from functools import lru_cache
from random import Random

from experiments.prism05_data import TRAIN, STATES, programs, trace

# The binder extracts references, never computes an action's effect.
SHAPES = tuple([f"Move {n} from A to B." for n in range(1,5)] +
               [f"Add {n} to A." for n in (1,2)] + [f"Remove {n} from A." for n in (1,2)])
SHAPE_ID = {text:i for i,text in enumerate(SHAPES)}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
NAMES = tuple(f"{a}{b}" for a in ("amber","silver","jade","blue","ruby","green","lime","black")
              for b in range(128))


def bind(names, commands):
    if len(names)!=4 or len(set(names))!=4 or not all(NAME.fullmatch(k) for k in names):
        raise ValueError("Expected four distinct single-word identifiers")
    index = {name:i for i,name in enumerate(names)}
    result = []
    for command in commands:
        words = command.strip().rstrip(".").split()
        if len(words)==6 and words[0]=="Move" and words[2]=="from" and words[4]=="to":
            a,b = words[3],words[5]
            words[3],words[5] = "A","B"
            if a==b:
                raise ValueError("Source and destination must differ")
        elif len(words)==4:
            a = b = words[3]
            words[3] = "A"
        else:
            raise ValueError(command)
        try:
            result.append((SHAPE_ID[" ".join(words)+"."],index[a],index[b]))
        except KeyError as e:
            raise ValueError(f"Unknown entity or action in {command}") from e
    if not result:
        raise ValueError("Empty trajectory")
    return result


def parse(text):
    prefix,*commands = text.strip().rstrip(".").split(". ")
    fields = [f.split() for f in prefix.split(": ",1)[-1].split(", ")]
    names,values = zip(*fields,strict=True)
    state = tuple(map(int,values))
    if not all(0<=v<=7 for v in state):
        raise ValueError("Counts must be between 0 and 7")
    return names,state,bind(names,commands)


def describe(action, names):
    op,i,j,n = action
    if op=="move":
        return f"Move {n} from {names[i]} to {names[j]}."
    if op=="add":
        return f"Add {n} to {names[i]}."
    if op=="remove":
        return f"Remove {n} from {names[i]}."
    raise ValueError(op)


@lru_cache(None)
def alternatives(length):
    groups = defaultdict(list)
    for p in programs(length):
        groups[p[1:]].append(p)
    return [g for g in groups.values() if len(g)>1]


def paired_rows(length, count, seed):
    """Sample two programs differing only in the first command. Keep labels aligned."""
    rng = Random(f"prism06/{seed}/{length}")
    groups = alternatives(length)
    for _ in range(count):
        s = STATES[rng.choice(TRAIN)]
        p,q = rng.sample(rng.choice(groups),2)
        names = rng.sample(NAMES,4)
        order = rng.sample(range(4),4)
        shown = tuple(names[i] for i in order)
        for program in (p,q):
            actions = bind(shown,[describe(a,names) for a in program])
            yield (tuple(s[i] for i in order),actions,
                   [tuple(t[i] for i in order) for t in trace(s,program)])
