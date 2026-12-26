"""Paired v2/v3 protocol. Evaluation runs only after all six DEV selections."""
import argparse
import json
import random
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file, save_file
from experiments.paired_v3 import paired_deltas

from brizolite.criteria import paired
from brizolite.data import labels
from brizolite.nano import BASE, distribution
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.v2 import HEADS, SEEDS, metrics


def epoch(model, data, opt=None):
    predictions = {}
    model.train(opt is not None)
    for start in range(0, len(data), 64):
        rows, groups = zip(*data[start:start+64])
        logits = model(groups)
        losses = []
        for row, scores in zip(rows, logits):
            (key, q), = row["questions"].items()
            keys = labels(q)
            p = distribution(scores[:len(q["criteria"])] / (1. if opt else model.temperature(q)), q)
            if opt:
                losses.append(-p[keys.index(row["gold"][key])])
            else:
                predictions[row["id"]] = {key:dict(zip(keys, p.exp().tolist()))}
        if opt:
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    if not opt:
        return predictions


@torch.no_grad()
def score(model, data):
    return metrics(data, epoch(model, data))


def fit(model, bank, seed, path):
    rng = random.Random(seed)
    opt = torch.optim.AdamW([
        dict(params=model.reader.parameters(), lr=.001),
        dict(params=[v for v in model.encoder.parameters() if v.requires_grad], lr=2e-5)
    ])
    best = float("inf")
    for step in range(1, 7):
        start = monotonic()
        train = bank["train"].copy()
        rng.shuffle(train)
        random.Random(seed*100+step).shuffle(train)
        epoch(model, train, opt)
        dev = score(model, bank["dev"])
        criteria = score(model, bank["criteria"])
        loss = (dev["nll"] + criteria["nll"]) / 2
        if loss < best:
            best = loss
            selected = dict(epoch=step, dev=dev, criteria=criteria)
            save_file(model.tuning_state(), path)
        print(model.kind, seed, step, round(loss,4), round(dev["accuracy"],3),
              round(criteria["accuracy"],3), round(monotonic()-start,1), "s")
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/v3"))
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
    results, changes = {}, {}
    for kind in ("reader", "joint"):
        results[kind] = {}
        model = NanoV3(kind, args.base)
        bank = {k:model.prepare(v) for k,v in splits.items()}
        if args.test:
            old, new = [], []
            reference = json.loads(Path("checkpoints/nano-v2/test.json").read_text())[kind]
        for seed in SEEDS:
            model = NanoV3(kind, args.base)
            torch.manual_seed(seed)
            model.reader = HEADS[kind](model.encoder.config.hidden_size)
            path = args.out / f"{kind}-{seed}.safetensors"
            if args.test:
                # Evaluate the frozen baseline through the same cached-prefix path.
                baseline = Path("checkpoints/nano-v2") / path.name
                model.reader.load_state_dict(load_file(baseline))
                with torch.no_grad():
                    old.append({k:epoch(model, v) for k,v in bank.items()})
                    model.restore(path)
                    new.append({k:epoch(model, v) for k,v in bank.items()})
                for k, v in bank.items():
                    observed = metrics(v, old[-1][k])
                    expected = reference[str(seed)][k]
                    if observed["tasks"] != expected["tasks"] or observed.get("all") != expected.get("all"):
                        raise ValueError(f"Frozen baseline drift for {kind}/{seed}/{k}")
                selected = {k:metrics(v, new[-1][k]) for k,v in bank.items()}
                print(kind, seed, [s["accuracy"] for s in selected.values()])
            else:
                selected = fit(model, bank, seed, path)
            results[kind][seed] = selected
            target = "test.json" if args.test else "validation.json"
            (args.out/target).write_text(json.dumps(results, indent=2)+"\n")
        if args.test:
            changes[kind] = {
                k: paired_deltas(rows, [p[k] for p in old], [p[k] for p in new])
                for k, rows in splits.items()
            }
            (args.out/"changes.json").write_text(json.dumps(changes, indent=2)+"\n")
        del bank


if __name__ == "__main__":
    main()
