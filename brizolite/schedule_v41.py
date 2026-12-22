"""Preserve v4's first 936 optimizer steps, then finish six full passes."""
from random import Random


def stages():
    first = list(range(50_000))
    Random(400).shuffle(first)
    prefix = Random(401).sample(first, 9_808)
    used = set(prefix)
    tail = [i for i in first if i not in used]
    Random(402).shuffle(tail)
    yield first
    yield prefix
    yield tail
    for epoch in range(3, 7):
        order = first.copy()
        Random(400 + epoch).shuffle(order)
        yield order
