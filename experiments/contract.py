"""Numerical counterexamples and reference properties, no model required."""
from math import exp, isclose
from itertools import permutations


def sigmoid(x):
    return 1 / (1 + exp(-x))


def odds(scores, temperature):
    return exp((scores[0] - scores[1]) / temperature)


def coverage(scores):
    return sigmoid(max(scores))


def centered(scores):
    # A permutation-equivariant operation available to a set head.
    return [s - sum(scores) / len(scores) for s in scores]


if __name__ == "__main__":
    pair, extended = [2, 0], [2, 0, -4]
    assert isclose(odds(pair, 1), odds(extended, 1))
    assert coverage(pair) == coverage(extended)
    for order in permutations(extended):
        assert isclose(coverage(centered(order)), coverage(centered(extended)))
    for name, a, b in [
        ("K-dependent temperature, odds", odds(pair, 1), odds(extended, 2)),
        ("post-set coverage", coverage(centered(pair)), coverage(centered(extended))),
        ("common shift, coverage", coverage(pair), coverage([0, -2])),
    ]:
        assert not isclose(a, b)
        print(f"{name}: {a:.4f} -> {b:.4f}")
    assert isclose(odds(pair, 1), odds([0, -2], 1))
