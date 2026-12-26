"""Matched continuation from v4.1. Same data, batches, seeds and optimizer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from brizolite.corpus_v4 import ROOT, norm
from brizolite.criteria import paired
from brizolite.data import labels
from brizolite.nano import BASE, distribution
from brizolite.semantic import quartets
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.negation_v4 import pairs
from experiments.v2 import SEEDS
from experiments.v3 import score
from experiments.v4 import read

BASELINE = Path("checkpoints/nano-v41")
OUT = Path("runs/v5")


def corpus(generator=quartets):
    if sha256((ROOT/"train.jsonl").read_bytes()).hexdigest() != "af06939f62d52b28de70e066362198a3a57692aa21aca62fe84d1d8be26b57f6":
        raise ValueError("Rebuild the v4 corpus")
    original = read("train")
    replay = Random(50).sample(original, 6400)
    added = [row for group in generator() for row in group]
    reserved = load("dev") + load("test") + read("real")
    for split in ("control","reword","transfer","dev"):
        reserved.extend(paired(split))
    reserved.extend(row for group in quartets(True) for row in group)
    held = {norm(r["state"]) for r in reserved}
    held.update(norm(t) for _,texts,_,_ in pairs() for t in texts)
    assert not held.intersection(norm(r["state"]) for r in original+added)
    assert len({r["id"] for r in added+replay}) == 12800
    return added+replay


def contrast(logits):
    # For each quartet, positive and negative states should separate on the
    # edited question while preserving log odds on the unrelated question.
    margins = (logits[:,0] - logits[:,1]).reshape(-1,4)
    changed = F.softplus(2.0 - (margins[:,0] - margins[:,2])).mean()
    stable = F.smooth_l1_loss(margins[:,1], margins[:,3])
    return changed, stable


def batches(bank, seed, step):
    rng = Random(f"v5/{seed}/{step}")
    groups = list(range(0,6400,4))
    other = list(range(6400,12800))
    rng.shuffle(groups)
    rng.shuffle(other)
    for k in range(200):
        batch = [bank[i+j] for i in groups[k*8:(k+1)*8] for j in range(4)]
        yield batch + [bank[i] for i in other[k*32:(k+1)*32]]


def fit(model, bank, seed, use_contrast, weights=(.25, .1), *, batch_fn=batches, objective=None, arm=None, lr_scale=1.):
    opt = torch.optim.AdamW([
        dict(params=model.reader.parameters(), lr=1e-4*lr_scale),
        dict(params=[v for v in model.encoder.parameters() if v.requires_grad], lr=1e-5*lr_scale)
    ])
    history = []
    for step in (1,2):
        model.train()
        for batch in batch_fn(bank["train"], seed, step):
            rows, groups = zip(*batch)
            logits = model(groups)
            losses = []
            for row, scores in zip(rows, logits):
                (key,q), = row["questions"].items()
                p = distribution(scores[:len(q["criteria"])], q)
                losses.append(-p[labels(q).index(row["gold"][key])])
            losses = torch.stack(losses)
            loss = losses.mean() if objective is None else objective(losses,logits,rows,arm)
            if use_contrast:
                changed, stable = contrast(logits[:32])
                loss = loss + weights[0]*changed + weights[1]*stable
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        history.append({k:score(model, bank[k]) for k in ("dev","criteria")})
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows = corpus()
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"train.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    results = {}
    start = monotonic()
    for kind in ("reader","joint"):
        model = NanoV3(kind,args.base)
        bank = {"train":model.prepare(rows), "dev":model.prepare(load("dev")),
                "criteria":model.prepare(list(paired("dev")))}
        results[kind] = {}
        for seed in SEEDS:
            name = f"{kind}-{seed}.safetensors"
            for arm in ("nll","contrast"):
                folder = args.out/arm
                folder.mkdir(exist_ok=True)
                torch.manual_seed(seed)
                model.restore(BASELINE/name)
                history = fit(model, bank, seed, arm=="contrast")
                save_file(model.tuning_state(), folder/name)
                results[kind].setdefault(arm,{})[seed] = history
                (args.out/"validation.json").write_text(json.dumps(results,indent=2)+"\n")
                print(kind,seed,arm,round(monotonic()-start),[h["criteria"]["accuracy"] for h in history])
        del bank


if __name__ == "__main__":
    main()
