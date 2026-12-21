"""Matched changes, clustered by source across edits and the three fixed seeds."""
from collections import defaultdict
import numpy as np

from brizolite.metrics import winner


def paired_deltas(rows, before, after):
    """Report accuracy and success on both sides of required answer changes."""
    if len(before) != len(after) or not before:
        raise ValueError("Expected matched runs")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    samples = defaultdict(list)
    for group in groups.values():
        hits = []
        for runs in (before, after):
            hits.append([[int(winner(pred[r["id"]][r["template"]]) == r["gold"][r["template"]])
                          for r in group] for pred in runs])
        hits = np.asarray(hits)
        samples["accuracy"].append(hits)
        if len(group) == 2:
            key = "change" if group[0]["gold"] != group[1]["gold"] else "stable"
            samples[key].append(hits.all(2, keepdims=True))
    rng = np.random.default_rng(17)
    results = {}
    for key, sample in samples.items():
        old, new = np.stack(sample, axis=1).astype(int)
        delta = (new-old).mean(axis=(1, 2))
        bootstrap = rng.choice(delta, (5000, len(delta)), replace=True).mean(1)
        results[key] = dict(sources=len(sample), observations=old.size,
                            corrected=int((new>old).sum()), lost=int((new<old).sum()),
                            delta=float(delta.mean()), ci95=np.quantile(bootstrap,[.025,.975]).tolist())
    return results
