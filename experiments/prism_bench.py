"""Interleaved batch-one CPU benchmark using the public predict API."""
import json
import platform
from itertools import permutations
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

import torch

from brizolite.v3 import NanoV3
from experiments.prism_data import evaluation

ROOT = Path("checkpoints/ray-prism")
PATHS = {"base": Path("checkpoints/nano-v6.6/full/joint-17.safetensors"),
         "ray": ROOT/"ray-17.safetensors", "prism": ROOT/"prism-17.safetensors"}


def main():
    torch.set_num_threads(1)
    models = {k:NanoV3("joint", ".ettin").restore(path) for k,path in PATHS.items()}
    rng = Random(170)
    cases = [row for _, rows in evaluation() for row in rng.sample(rows, 64)]
    rng.shuffle(cases)
    orders = list(permutations(models))
    times = {key:[] for key in models}
    for i, (state, q, *_) in enumerate(cases[:30]+cases):
        for key in orders[i % len(orders)]:
            model = models[key]
            t = perf_counter_ns()
            model.predict(state, q)
            ms = (perf_counter_ns()-t)/1e6
            if i >= 30:
                times[key].append(ms)
    report = dict(machine=platform.machine(), system=platform.system(), torch=torch.__version__,
                  threads=torch.get_num_threads(), samples=len(cases), warmup=30, seed=17, ms={})
    for key, values in times.items():
        report["ms"][key] = dict(p50=median(values), p95=quantiles(values, n=100, method="inclusive")[94])
    print(report)
    (ROOT/"latency.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
