"""Metrics on full distributions including the null outcome."""
import math
from collections import defaultdict
from statistics import mean

from .data import NULL, labels, validate


def check(p, q):
    if (set(p) != set(labels(q)) or
            any(type(x) not in (int, float) or not 0 <= x <= 1 for x in p.values())
            or abs(sum(p.values()) - 1) > 1e-6):
        raise ValueError("invalid probability distribution")


def winner(p):
    return min(p, key=lambda k: (-p[k], k))


def rps(q, p, y):
    order = sorted(q["values"], key=q["values"].get)
    delta = 0
    terms = []
    for k in order[:-1]:
        delta += p[k] - (k == y)
        terms.append(delta ** 2)
    return mean(terms)


def summary(items):
    bins = defaultdict(list)
    for x in items:
        bins[min(9, int(x["confidence"] * 10))].append(x)
    reliability = [
        dict(bin=i, n=len(group), confidence=mean(x["confidence"] for x in group),
             accuracy=mean(x["accuracy"] for x in group))
        for i, group in sorted(bins.items())]
    curve = []
    for threshold in (0, .5, .7, .8, .9, .95, .99):
        kept = [x for x in items if x["confidence"] >= threshold]
        curve.append(dict(threshold=threshold, acceptance=len(kept)/len(items),
                          risk=1-mean(x["accuracy"] for x in kept) if kept else None))
    result = {k: mean(x[k] for x in items) for k in ("accuracy", "nll", "brier")}
    result.update(n=len(items), reliability=reliability, risk_coverage=curve,
                  ece=sum(b["n"] * abs(b["accuracy"] - b["confidence"])
                          for b in reliability) / len(items))
    if "rps" in items[0]:
        result["rps"] = mean(x["rps"] for x in items)
    return result


def evaluate(rows, predictions):
    tasks, errors, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    groups = defaultdict(dict)
    slices = defaultdict(list)
    seen = set()
    for row in rows:
        validate(row)
        uid = row["id"]
        if uid in seen or uid not in predictions or predictions[uid].keys() != row["questions"].keys():
            raise ValueError("duplicate or mismatched fixture")
        seen.add(uid)
        for k, q in row["questions"].items():
            p, y = predictions[uid][k], row["gold"][k]
            check(p, q)
            w = winner(p)
            item = dict(accuracy=int(w == y), confidence=p[w],
                        nll=-math.log(max(p[y], 1e-15)),
                        brier=sum((v - (a == y))**2 for a, v in p.items()))
            if q["type"] == "score":
                item["rps"] = rps(q, p, y)
            if q["open_set"]:
                if y == NULL:
                    errors["false_accept/" + row["null_reason"]].append(w != NULL)
                else:
                    errors["false_null"].append(w == NULL)
            tasks[k].append(item)
            slices["held_out" if row["novel"] else "familiar"].append(item["accuracy"])
            group = groups[row["source"], k]
            if row["edit"] in group:
                raise ValueError("duplicate edit")
            group[row["edit"]] = (y, w)
    if not seen or seen != predictions.keys():
        raise ValueError("empty or extra predictions")
    for (_, k), group in groups.items():
        gold, pred = group.pop("base")
        for edit, (y, w) in group.items():
            name = edit + "/" + k
            if gold != y:
                pairs[name + "/required_success"].append(pred == gold and w == y)
            else:
                pairs[name + "/collateral_flip"].append(pred != w)
    def rates(table):
        return {k: dict(n=len(v), rate=mean(v)) for k, v in table.items()}
    reports = {k: summary(v) for k, v in tasks.items()}
    return dict(tasks=reports, macro={k: mean(v[k] for v in reports.values())
                                     for k in ("accuracy", "nll", "brier", "ece")},
                slice_accuracy=rates(slices), null_errors=rates(errors), pairs=rates(pairs))
