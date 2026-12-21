"""Run all dev selections before evaluating either unseen split."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file

from brizolite.criteria import paired
from brizolite.nano import BASE, Reader
from brizolite.train import load, prepare, run
from brizolite.metrics import evaluate, winner
from brizolite.v2 import Variant, Joint, Pooled, prepare_joint

HEADS = {"pooled": Pooled, "reader": Reader, "joint": Joint}
SEEDS = (17, 29, 43)


def metrics(data, predictions):
    rows = [r for r, *_ in data]
    report = evaluate(rows, predictions)
    result = dict(report["macro"], tasks={k:v["accuracy"] for k,v in report["tasks"].items()})
    for channel in ("instruction", "definition", "all"):
        groups = {}
        for r in rows:
            if "channel" in r and channel in ("all", r["channel"]):
                key, = r["questions"]
                groups.setdefault(r["source"], []).append(
                    (r["gold"][key], winner(predictions[r["id"]][key])))
        if not groups:
            continue
        change, stable, flips = [], [], []
        for (y, p), (z, q) in groups.values():
            if y != z:
                change.append(p == y and q == z)
            else:
                stable.append(p == y and q == z)
                flips.append(p != q)
        result[channel] = dict(change=mean(change), stable=mean(stable),
                               false_flip=mean(flips), n_change=len(change), n_stable=len(stable))
    return result


@torch.no_grad()
def score(head, data):
    return metrics(data, run(head.eval(), data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    if args.test:
        splits = {s:list(paired(s)) for s in ("control", "reword", "transfer")}
        splits["legacy"] = load("test")
    else:
        splits = dict(train=load("train")+list(paired("train")),
                      dev=load("dev"), criteria=list(paired("dev")))
    print({k:len(v) for k,v in splits.items()})
    results = {}
    shared = None
    for kind, factory in HEADS.items():
        model = Variant(kind, args.base)
        if kind == "joint":
            bank = {k: prepare_joint(model, v) for k, v in splits.items()}
        else:
            if shared is None:
                shared = {k: prepare(model, v) for k, v in splits.items()}
            bank = shared
        results[kind] = {}
        print(kind, sum(p.numel() for p in model.parameters()))
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            head = factory(model.encoder.config.hidden_size)
            path = args.out / f"{kind}-{seed}.safetensors"
            if not args.test:
                opt = torch.optim.AdamW(head.parameters(), lr=.001)
                best = float("inf")
                for epoch in range(1, 7):
                    train = bank["train"].copy()
                    rng.shuffle(train)
                    # run() also shuffles, seeded identically across architectures.
                    random.seed(seed*100+epoch)
                    run(head.train(), train, opt)
                    dev = score(head, bank["dev"])
                    criteria = score(head, bank["criteria"])
                    loss = (dev["nll"] + criteria["nll"]) / 2
                    if loss < best:
                        best = loss
                        selected = dict(epoch=epoch, dev=dev, criteria=criteria)
                        save_file(head.state_dict(), path)
                print(kind, seed, selected["epoch"], selected["dev"]["accuracy"],
                      selected["criteria"]["all"])
            else:
                head.load_state_dict(load_file(path))
                selected = {k:score(head, v) for k,v in bank.items()}
                print(kind, seed, [s["accuracy"] for s in selected.values()])
            results[kind][seed] = selected
            target = "test.json" if args.test else "validation.json"
            (args.out/target).write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
