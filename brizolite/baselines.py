"""Fixed-task references. Fit on training data only."""
import math
import re
from collections import Counter, defaultdict

from .data import labels


def features(state):
    words = re.findall(r"\w+", state.lower())
    return Counter(words + [a + " " + b for a, b in zip(words, words[1:])])


def unit(v):
    norm = math.sqrt(sum(x*x for x in v.values())) or 1
    return {k: x/norm for k, x in v.items()}


def fit(rows, method):
    rows = list(rows)
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("expected training rows only")
    if method not in ("prior", "tfidf"):
        raise ValueError(method)
    df = Counter()
    for r in rows:
        df.update(features(r["state"]).keys())
    idf = {k: 1 + math.log((1+len(rows))/(1+n)) for k, n in df.items()}

    def vector(state):
        return unit({k: n*idf[k] for k, n in features(state).items() if k in idf})

    counts = Counter()
    sums = defaultdict(Counter)
    for r in rows:
        x = vector(r["state"])
        for key in r["gold"].items():
            counts[key] += 1
            sums[key].update(x)
    centers = {key: unit(v) for key, v in sums.items()}

    def predict(state, questions):
        x = vector(state)
        result = {}
        for k, q in questions.items():
            weights = {}
            for a in labels(q):
                center = centers.get((k, a), {})
                similarity = sum(v*center.get(t, 0) for t, v in x.items())
                weights[a] = counts[k, a]+1 if method == "prior" else math.exp(10*similarity)
            result[k] = {a: v/sum(weights.values()) for a, v in weights.items()}
        return result
    return predict
