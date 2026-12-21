"""Numerical reference for the strict reader. The callback replaces the encoder."""
import math
from .data import NULL


def read(state, questions, score, *, cache=None, width=8, budget=128,
         temperature=1.0, revision="v1"):
    if width < 1 or budget < 1 or temperature <= 0:
        raise ValueError("invalid inference parameters")
    # Whitespace tokens are only a fixture for testing state budgeting.
    tokens = tuple(state.split()[:budget])
    outputs = {}
    for key, q in questions.items():
        options = list(q["criteria"].items())
        logits = {}
        for start in range(0, len(options), width):
            for label, definition in options[start:start+width]:
                schema = (q["type"], q["instructions"], definition,
                          q.get("values", {}).get(label))
                # This reference caches scores, so state is part of the key.
                index = revision, tokens, schema
                if cache is not None and index in cache:
                    value = cache[index]
                else:
                    value = score(tokens, schema)
                    if cache is not None:
                        cache[index] = value
                logits[label] = value
        peak = max(logits.values())
        weights = {k: math.exp((v-peak)/temperature) for k, v in logits.items()}
        total = math.fsum(weights.values())
        rho = math.exp(min(peak, 0))/(1+math.exp(-abs(peak))) if q["open_set"] else 1
        outputs[key] = {k: rho*v/total for k, v in weights.items()}
        if q["open_set"]:
            outputs[key][NULL] = 1-rho
    return outputs
