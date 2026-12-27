"""Each task maps ordered triples to binary labels. Labels can be inverted."""
from itertools import product
from random import Random

TRAIN = ("threshold","compare","equal","largest","both_high","near")
HELD = ("parity","between","sum","ascending")
GRID = list(product(range(1,10),repeat=3))


def rule(name,x):
    a,b,c = x
    if name=="threshold": return a>4
    if name=="compare": return a>b
    if name=="equal": return a==b
    if name=="largest": return a>max(b,c)
    if name=="both_high": return a>4 and b>4
    if name=="near": return abs(a-b)<=2
    if name=="parity": return a%2==0
    if name=="between": return min(b,c)<a<max(b,c)
    if name=="sum": return a+b>c
    if name=="ascending": return a<b<c
    raise ValueError(name)


def evaluation(known=False):
    for name in TRAIN if known else HELD:
        rng = Random("v7/"+name)
        pools = [[i for i,x in enumerate(GRID) if rule(name,x)==y] for y in (False,True)]
        # 80 distinct queries per family. The same query is tested twice.
        queries = [rng.sample(pool,40) for pool in pools]
        for j in range(80):
            query = queries[j%2][j//2]
            support = [rng.sample([i for i in pool if i!=query],4) for pool in pools]
            pairs = []
            for a,b in zip(*support):
                pair = [a,b]
                rng.shuffle(pair)
                pairs.extend(pair)
            for invert in (False,True):
                yield name,pairs+[query],[int(rule(name,GRID[i])!=invert) for i in pairs+[query]]
