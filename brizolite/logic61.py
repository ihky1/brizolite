"""Factorial test of rule transfer. Hold out both nouns and status vocabularies."""
from itertools import product
from random import Random

from .data import validate

TRAIN = {
    "lights": ("red-light blue-light green-light yellow-light pink-light white-light", "on", "off"),
    "access": ("gate door locker safe cabinet entrance", "locked", "unlocked"),
    "stock": ("shirt coat sweater jacket scarf hat", "available", "sold out"),
    "devices": ("printer scanner camera speaker router monitor", "connected", "disconnected"),
}
HELD = {
    "banking": ("transfer payment withdrawal deposit refund transaction", "approved", "declined"),
    "booking": ("flight hotel taxi cruise tour rental", "confirmed", "cancelled"),
    "calendar": ("meeting workshop lecture interview session conference", "online", "in person"),
    "shipping": ("parcel order shipment letter package envelope", "delivered", "in transit"),
}
OPS = ("A","B","NOT","AND","OR","AND NOT","XOR","IF")


def rules(a,b):
    return (a,b,not a,a and b,a or b,a and not b,a!=b,not a or b)


def statements(x,y,positive,control=False,alternate=False):
    a,b = (f"the {k} is {positive}" for k in (x,y))
    negative = lambda k: f"the {k} is not {positive}"
    if alternate:
        return (a,b,f"it is false that {a}",f"{a} and {b}",f"{a} or {b} or both",
                f"{a} but {negative(y)}",f"either {a} or {b}, but not both",
                f"{a} only if {b}")
    both = f"both the {x} and the {y} are {positive}"
    either = f"at least one of the two ({x}, {y}) is {positive}"
    if control:
        return (a,b,b,both,either,both,a,either)
    return (a,b,negative(x),both,either,f"{a} and {negative(y)}",
            f"exactly one of the two ({x}, {y}) is {positive}",f"if {a}, then {b}")


def generate(split="train",control=False):
    if split not in ("train","seen","transfer","alternate"):
        raise ValueError(split)
    held = split in ("transfer","alternate")
    yield from worlds(HELD if held else TRAIN,split,control,held)


def worlds(topics,split,control=False,held=True):
    for topic,(words,yes,no) in topics.items():
        rng = Random("nano61/"+topic)
        nouns = [w.replace("-"," ") for w in words.split()]
        # Keep the distractors independent and the same across all four truth assignments.
        seen = set()
        for i in range(70 if not held else 20):
            while True:
                x,y,u,v = rng.sample(nouns,4)
                order = rng.sample([x,y,u,v],4)
                key = tuple(order)
                if key not in seen:
                    seen.add(key)
                    break
            c,d = bool(i&1),bool(i&2)
            if (split=="train" and i>=50) or (split=="seen" and i<50):
                continue
            for a,b in product((False,True),repeat=2):
                state = dict(zip((x,y,u,v),(a,b,c,d)))
                text = " ".join(f"The {k} is {yes if state[k] else no}." for k in order)
                source = f"{split}-{topic}-{i}-{int(a)}{int(b)}"
                truths = (a,b,b,a and b,a or b,a and b,a,a or b) if control else rules(a,b)
                for j,(claim,truth) in enumerate(zip(statements(x,y,yes,control,split=="alternate"),truths,strict=True)):
                    q = dict(type="noul",instructions=f"Is this true? {claim}.",
                             criteria={"true":"Yes","false":"No"},open_set=False)
                    row = dict(id=f"{source}/{j}",source=source,version=1,state=text,
                               questions={"logic":q},gold={"logic":str(truth).lower()},
                               template="logic",edit="base" if j==0 else str(j),
                               novel=held,split=split if split in ("train","cal") else "test",
                               domain=topic,op=(("A","B","B","AND","OR","AND","A","OR") if control else OPS)[j],
                               annotator="logic-v61",licence="Apache-2.0",evidence={},null_reason=None)
                    validate(row)
                    yield row
