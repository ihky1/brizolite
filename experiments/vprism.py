"""Ray vs Ray + Prism. Same Nano Joint at inference, latent transition loss during tuning."""
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from brizolite.nano import Nano
from brizolite.v3 import NanoV3
from experiments.jepa.order_model import prototypes, indices, lookup
from experiments.jepa.orders import FIELDS
from experiments.prism_data import training, evaluation

OUT = Path("runs/vprism")
BASE = Path("checkpoints/nano-v6.6/full")
STEPS = 480


def tokenize(model, rows):
    paths = [text for state, q, *_ in rows for text in model.paths(state, q)]
    batch = model.tokenizer(paths, padding=True, return_tensors="pt")
    if batch.input_ids.shape[1] > 128:
        raise ValueError("context overflow")
    labels = torch.tensor([int(not r[2]) for r in rows])
    return batch.input_ids, batch.attention_mask, labels


def forward(model, ids, mask):
    h = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    features = torch.cat((h[:, 0], pooled), 1).view(-1, 2, 512)
    return model.reader(None, None, features), features.mean(1)


class Prism(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 192), nn.GELU(),
                                   nn.Linear(192, len(FIELDS)*32))
        self.out = nn.Linear(32, 256, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, context, before):
        return before + self.out(self.delta(context).view(-1, len(FIELDS), 32))


def batches(model, rows, size, bank=None):
    data = []
    for i in range(0, len(rows), size):
        block = rows[i:i+size]
        args = [v.cuda() for v in tokenize(model, block)]
        if bank is not None:
            orders = [r for r in block if r[3] is not None]
            assert block[:24] == orders
            args.extend(indices([r[k] for r in orders], "cuda") for k in (3, 4))
        data.append(args)
    return data


@torch.no_grad()
def evaluate(model, sets):
    model.eval()
    result = {}
    for name, data in sets.items():
        right = torch.cat([forward(model, ids, mask)[0].argmax(1) == y for ids, mask, y in data])
        item = dict(count=len(right), accuracy=right.float().mean().item())
        if name not in ("rules", "retention"):
            item["pair"] = right.view(-1, 2).all(1).float().mean().item()
        result[name] = item
    return result


def fit(model, data, bank, seed, hybrid):
    model.restore(BASE/f"joint-{seed}.safetensors")
    torch.manual_seed(seed)
    prism = Prism().cuda()
    groups = [dict(params=[p for p in model.encoder.parameters() if p.requires_grad], lr=2e-5),
              dict(params=model.reader.parameters(), lr=1e-4)]
    if hybrid:
        groups.append(dict(params=prism.parameters(), lr=.001))
    opt = torch.optim.AdamW(groups, fused=True)
    # Keep dropout off in both arms, as in NanoV3.restore. Gradients still flow.
    torch.cuda.synchronize()
    start = perf_counter()
    losses = []
    for ids, mask, y, a, b in data:
        logits, features = forward(model, ids, mask)
        loss = F.cross_entropy(logits, y)
        if hybrid:
            predicted = prism(features[:len(a)], lookup(bank, a))
            distance = (predicted-lookup(bank, b)).square().sum(-1)
            auxiliary = (distance*(1+7*(a != b))).mean()
            losses.append(auxiliary.detach())
            loss = loss + .25*auxiliary
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    stats = dict(seconds=perf_counter()-start)
    if hybrid:
        stats.update(first50=torch.stack(losses[:50]).mean().item(),
                     last50=torch.stack(losses[-50:]).mean().item())
    return stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    bank = prototypes(Nano(".ettin").cuda().eval())
    model = NanoV3("joint", ".ettin").cuda()
    sets = {name:batches(model, rows, 48) for name, rows in evaluation()}
    report = dict(gpu=torch.cuda.get_device_name(), steps=STEPS, runs=[],
                  parameters=sum(p.numel() for p in model.parameters()),
                  auxiliary=sum(p.numel() for p in Prism().parameters()))
    for seed in (17, 29, 43):
        data = batches(model, list(training(seed, STEPS)), 32, bank)
        model.restore(BASE/f"joint-{seed}.safetensors")
        for arm in (("base", "prism", "ray") if seed == 29 else ("base", "ray", "prism")):
            stats = {} if arm == "base" else fit(model, data, bank, seed, arm == "prism")
            scores = evaluate(model, sets)
            print(seed, arm, stats, [round(v["accuracy"], 4) for v in scores.values()])
            report["runs"].append(dict(seed=seed, arm=arm, scores=scores, **stats))
            if seed == 17 and arm != "base":
                save_file(model.tuning_state(), OUT/f"{arm}-17.safetensors")
    (OUT/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
