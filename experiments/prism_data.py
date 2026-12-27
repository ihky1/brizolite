"""Paired decisions about order edits, with entire operations reserved for transfer."""
from functools import lru_cache
from random import Random

from brizolite.transfer66 import examples
from experiments.jepa.orders import FIELDS, WORDS, phrases, states, transition

HELD = ("pack", "return", "locker", "paper")
TRAIN = tuple(op for op in WORDS if op not in HELD)
TEXT = {op: phrases(op) for op in WORDS}
QUESTION = {"change": dict(type="noul", instructions="Will this request change the order?",
                           criteria={"true":"Yes", "false":"No"}, open_set=False)}


def prompt(state, command):
    return " ".join(f"{k}: {v}." for k, v in zip(FIELDS, state)) + " Request: " + command


@lru_cache(None)
def pool(test, op, active):
    return tuple(s for s in states()[int(test)] if (transition(s, op) != s) == active)


def pair(rng, op, variant, test):
    for active in (True, False):
        before = rng.choice(pool(test, op, active))
        yield prompt(before, TEXT[op][variant]), QUESTION, active, before, transition(before, op)


def logic(row):
    return row["state"], row["questions"], row["gold"]["logic"] == "true", None, None


def training(seed, steps):
    rng = Random(seed)
    replay = list(map(logic, examples()))
    for _ in range(steps):
        for op in rng.sample(TRAIN, 12):
            yield from pair(rng, op, rng.randrange(90), False)
        yield from rng.sample(replay, 8)


def evaluation():
    # Keep before states identical across wording tests, without duplicate rows per phrase.
    for name, ops, variants in (("known", TRAIN, (0, 1)), ("reword", TRAIN, range(90, 94)),
                                ("unseen", HELD, range(0, 6)), ("both", HELD, range(90, 94))):
        rows = []
        for op in ops:
            n = min(16, len(pool(True, op, True)), len(pool(True, op, False)))
            rng = Random("prism/"+op)
            yes, no = [rng.sample(pool(True, op, flag), n) for flag in (True, False)]
            for v in variants:
                for a, b in zip(yes, no):
                    for s in (a, b):
                        t = transition(s, op)
                        rows.append((prompt(s, TEXT[op][v]), QUESTION, s != t, s, t))
        yield name, rows
    for name, familiar in (("retention", True), ("rules", False)):
        yield name, list(map(logic, examples(True, familiar)))
