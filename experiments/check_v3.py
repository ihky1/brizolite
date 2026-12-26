"""Verify what moved and compare cached prefix inference with full predict()."""
import argparse
import json
from pathlib import Path

import torch

from brizolite.data import questions
from brizolite.nano import BASE
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.check_v2 import close
from experiments.v2 import SEEDS
from experiments.v3 import epoch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--kind", choices=("reader","joint"))
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = "The package arrived yesterday but my card was charged twice. Please refund me today."
    report = {}
    for kind in ((args.kind,) if args.kind else ("reader", "joint")):
        model = NanoV3(kind, args.base).eval()
        original = {k:v.clone() for k,v in model.encoder.named_parameters()}
        probes = model.prepare(load("dev")[::50])
        stats = {k:dict(max_delta=0., above_tolerance=0, flips=0) for k in ("parity","structural")}
        stats["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        for seed in SEEDS:
            model.restore(args.out/f"{kind}-{seed}.safetensors")
            for name, value in model.encoder.named_parameters():
                allowed = name.startswith(("layers.5.", "layers.6.", "final_norm."))
                assert value.requires_grad == allowed
                assert torch.equal(value, original[name]) != allowed, name
            cached = epoch(model, probes)
            for row, _ in probes:
                close(cached[row["id"]], model.predict(row["state"], row["questions"]), stats["parity"])
            qs = questions()
            ref = model.predict(state, qs)
            for k, q in qs.items():
                swapped = dict(q, criteria=dict(reversed(q["criteria"].items())))
                close({k:ref[k]}, model.predict(state,{k:swapped}), stats["structural"])
        report[kind] = stats
        print(kind, stats)
    (args.out/"checks.json").write_text(json.dumps(report,indent=2)+"\n")
    assert not any(stats[k]["above_tolerance"] or stats[k]["flips"]
                   for stats in report.values() for k in ("structural","parity"))


if __name__ == "__main__":
    main()
