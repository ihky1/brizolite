"""Fit frozen features on TRAIN, select on DEV, optionally evaluate transfer."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file, save_file

from .data import labels, validate
from .metrics import evaluate
from .nano import BASE, Nano, distribution, render


def load(split):
    rows = [json.loads(line) for line in Path(f"data/nano/{split}.jsonl").read_text().splitlines()]
    for row in rows:
        validate(row)
        if row["split"] != split or len(row["questions"]) != 1:
            raise ValueError(row["id"])
    return rows


def prepare(model, rows):
    prompts = {}
    for r in rows:
        q, = r["questions"].values()
        prompts[r["id"]] = render(q)
    texts = list(dict.fromkeys([r["state"] for r in rows] +
                               [s for group in prompts.values() for s in group]))
    bank = {}
    for i in range(0, len(texts), 64):
        batch = texts[i:i+64]
        bank.update(zip(batch, model.encode(batch)))
    return [(r, bank[r["state"]], torch.stack([bank[s].mean(0) for s in prompts[r["id"]]]))
            for r in rows]


def run(reader, data, optimizer=None):
    predictions = {}
    if optimizer:
        random.shuffle(data)
    for start in range(0, len(data), 64):
        rows, states, options = zip(*data[start:start+64])
        mask = pad_sequence([torch.ones(len(s), dtype=torch.bool) for s in states], batch_first=True)
        logits = reader(pad_sequence(states, batch_first=True), mask,
                        pad_sequence(options, batch_first=True))
        losses = []
        for r, scores in zip(rows, logits):
            (key, q), = r["questions"].items()
            logp = distribution(scores[:len(q["criteria"])], q)
            keys = labels(q)
            if optimizer:
                losses.append(-logp[keys.index(r["gold"][key])])
            else:
                predictions[r["id"]] = {key: dict(zip(keys, logp.exp().tolist()))}
        if optimizer:
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.)
            optimizer.step()
    return predictions


@torch.no_grad()
def report(reader, data):
    return evaluate([r for r, *_ in data], run(reader, data))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(4)
    model = Nano(args.base)
    print("total", sum(p.numel() for p in model.parameters()),
          "trainable", sum(p.numel() for p in model.reader.parameters()))
    checkpoint = args.out / "reader.safetensors"
    if args.transfer:
        model.reader.load_state_dict(load_file(checkpoint))
        result = report(model.reader, prepare(model, load("test")))
        print({k:v["accuracy"] for k,v in result["tasks"].items()})
        (args.out/"transfer.json").write_text(json.dumps(result, indent=2))
        return
    train, dev = [prepare(model, load(split)) for split in ("train", "dev")]
    optimizer = torch.optim.AdamW(model.reader.parameters(), lr=.001)
    best = float("inf")
    for epoch in range(args.epochs):
        run(model.reader, train, optimizer)
        result = report(model.reader, dev)
        print(epoch+1, result["macro"])
        if result["macro"]["nll"] < best:
            best = result["macro"]["nll"]
            save_file(model.reader.state_dict(), checkpoint)
            (args.out/"dev.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
