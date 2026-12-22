"""Fixed update budget, unchanged NanoV3. Share frozen prefix cache across seeds."""
import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from safetensors.torch import save_file

from brizolite.corpus_v4 import ROOT
from brizolite.criteria import paired
from brizolite.nano import BASE
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.v2 import HEADS, SEEDS, metrics
from experiments.v3 import epoch, score
from experiments.paired_v3 import paired_deltas


def read(name):
    with (ROOT/f"{name}.jsonl").open(encoding="utf-8") as lines:
        return [json.loads(s) for s in lines]


def schedule(n):
    # All rows once (782 updates), then 9808 sampled without replacement (154).
    if n != 50000:
        raise ValueError("The fixed-step v4 schedule expects 50,000 examples")
    indices = list(range(n))
    Random(400).shuffle(indices)
    yield indices
    yield Random(401).sample(indices, 9808)


def train(kind, args, results, *, extended=False):
    models, opts = {}, {}
    for seed in SEEDS:
        model = NanoV3(kind, args.base)
        torch.manual_seed(seed)
        model.reader = HEADS[kind](model.encoder.config.hidden_size)
        models[seed] = model
        opts[seed] = torch.optim.AdamW([
            dict(params=model.reader.parameters(), lr=.001),
            dict(params=[v for v in model.encoder.parameters() if v.requires_grad], lr=2e-5)
        ])
    # The cache provider stays at base weights. Only the first five blocks are cached.
    cache = NanoV3(kind, args.base)
    dev = cache.prepare(load("dev"))
    criteria = cache.prepare(list(paired("dev")))
    rows = read("train")
    assert len(rows)==50000 and all(r["split"]=="train" for r in rows)
    best = dict.fromkeys(SEEDS, float("inf"))
    results[kind] = {}
    start = monotonic()
    steps = 0
    if extended:
        from brizolite.schedule_v41 import stages
        reference = json.loads(Path("checkpoints/nano-v4/validation.json").read_text())[kind]
        history = {}
    for stage, indices in enumerate(stages() if extended else schedule(len(rows))):
        for offset in range(0, len(indices), 4096):
            bank = cache.prepare([rows[i] for i in indices[offset:offset+4096]])
            for seed in SEEDS:
                order = bank.copy()
                Random(f"{stage}/{offset}/{seed}").shuffle(order)
                epoch(models[seed], order, opts[seed])
                del order
            steps += (len(bank)+63)//64
            del bank
            print(kind, steps, "updates per seed", round(monotonic()-start), "s")
        for seed, model in models.items():
            first, second = score(model, dev), score(model, criteria)
            loss = (first["nll"]+second["nll"])/2
            print(kind, seed, steps, loss, first["accuracy"], second["accuracy"])
            if extended:
                history.setdefault(steps, {})[seed] = dict(dev=first, criteria=second, loss=loss)
                if steps == 936:
                    save_file(model.tuning_state(), args.out/"replay"/f"{kind}-{seed}.safetensors")
                    previous = reference[str(seed)]
                    delta = max(abs(current["nll"] - previous[key]["nll"])
                                for key, current in (("dev", first), ("criteria", second)))
                    print("v4 replay NLL delta", seed, delta)
                if steps == 4692:
                    save_file(model.tuning_state(), args.out/"final"/f"{kind}-{seed}.safetensors")
            if loss < best[seed]:
                best[seed] = loss
                save_file(model.tuning_state(), args.out/f"{kind}-{seed}.safetensors")
                results[kind][seed] = dict(steps=steps, dev=first, criteria=second)
        if extended:
            (args.out/f"{kind}-history.json").write_text(json.dumps(history, indent=2)+"\n")
        (args.out/"validation.json").write_text(json.dumps(results, indent=2)+"\n")
    assert steps == (4692 if extended else 936)


@torch.no_grad()
def evaluate(kind, args, results, changes):
    model = NanoV3(kind, args.base)
    reference = json.loads(Path("checkpoints/nano-v3/test.json").read_text())[kind]
    results[kind] = {seed:{} for seed in SEEDS}
    changes[kind] = {}
    for split in ("control", "reword", "transfer", "legacy", "real"):
        if split == "legacy":
            rows = load("test")
        elif split == "real":
            rows = read("real")
        else:
            rows = list(paired(split))
        bank = model.prepare(rows)
        old, new = [], []
        for seed in SEEDS:
            name = f"{kind}-{seed}.safetensors"
            old.append(epoch(model.restore(Path("checkpoints/nano-v3")/name), bank))
            baseline = metrics(bank, old[-1])
            if split != "real":
                expected = reference[str(seed)][split]
                assert baseline["tasks"] == expected["tasks"]
                assert baseline.get("all") == expected.get("all")
            else:
                results[kind][seed]["real_v3"] = baseline
            new.append(epoch(model.restore(args.out/name), bank))
            results[kind][seed][split] = metrics(bank, new[-1])
        changes[kind][split] = paired_deltas(rows, old, new)
        if split == "real":
            # Accuracy in metrics() is macro, while paired_deltas averages over rows.
            # Report both domains separately to avoid pooling the unequal sample sizes.
            for task in ("banking", "reviews"):
                subset = [r for r in rows if r["template"] == task]
                changes[kind][task] = paired_deltas(subset, old, new)
        print(kind, split, changes[kind][split]["accuracy"])
    for filename, obj in (("test",results),("changes",changes)):
        (args.out/f"{filename}.json").write_text(json.dumps(obj,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    results, changes = {}, {}
    for kind in ("reader", "joint"):
        if args.test:
            evaluate(kind, args, results, changes)
        else:
            train(kind, args, results)


if __name__ == "__main__":
    main()
