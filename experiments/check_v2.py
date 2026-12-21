"""Integration and CPU latency on a single short request, no schema cache."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from safetensors.torch import load_file

from brizolite.data import questions
from brizolite.metrics import check
from brizolite.nano import BASE
from brizolite.train import load, prepare, run
from brizolite.v2 import Variant, prepare_joint
from experiments.v2 import HEADS, SEEDS


def close(left, right, stats):
    assert set(left) == set(right)
    for k in left:
        assert set(left[k]) == set(right[k])
        delta = max(abs(p-right[k][a]) for a,p in left[k].items())
        stats["max_delta"] = max(delta, stats["max_delta"])
        stats["above_tolerance"] += int(delta >= 1e-5)
        stats["flips"] += int(max(left[k], key=left[k].get) != max(right[k], key=right[k].get))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = "The package arrived yesterday but my card was charged twice. Please refund me today."
    results = {}
    for kind in HEADS:
        model = Variant(kind, args.base).eval()
        encode = prepare_joint if kind == "joint" else prepare
        probes = encode(model, load("dev")[::50])
        structural, parity = [dict(max_delta=0., above_tolerance=0, flips=0) for _ in range(2)]
        for seed in SEEDS:
            model.reader.load_state_dict(load_file(args.out/f"{kind}-{seed}.safetensors"))
            qs = questions()
            p = model.predict(state, qs)
            for k, q in qs.items():
                check(p[k], q)
                swapped = dict(q, criteria=dict(reversed(q["criteria"].items())))
                close({k:p[k]}, model.predict(state, {k:swapped}), structural)
            cached = run(model.reader, probes)
            for r, *_ in probes:
                close(cached[r["id"]], model.predict(r["state"],r["questions"]), parity)
        print(kind, structural, parity)
        for _ in range(50):
            model.predict(state, qs)
        times = []
        for _ in range(1000):
            t = perf_counter_ns()
            model.predict(state, qs)
            times.append((perf_counter_ns()-t)/1e6)
        results[kind] = dict(structural=structural, parity=parity, p50_ms=median(times), p95_ms=sorted(times)[949],
                             params=sum(p.numel() for p in model.parameters()))
        print(kind, results[kind])
    (args.out/"latency.json").write_text(json.dumps(results, indent=2)+"\n")
    assert not any(v[k]["flips"] or v[k]["above_tolerance"] for v in results.values()
                   for k in ("structural", "parity")), "See latency.json and run experiments.precision_v2"


if __name__ == "__main__":
    main()
