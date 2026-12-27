"""Modal experiment. Factor the Cartesian dataset to cache frozen text features."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch.nn.functional import normalize

from brizolite.nano import Nano, REV
from .orders import WORDS, phrases, states, transition
from .order_model import OrderPredictor, decode, embed, indices, lookup, prototypes

ROOT = Path("runs/vjepa02")
STEPS, BATCH = 2400, 256
DEVICE = "cuda"


def pairs(rows, device=DEVICE):
    before = indices([s for s in rows for _ in WORDS], device)
    after = indices([transition(s, op) for s in rows for op in WORDS], device)
    return before, after


def metrics(before, after, pred):
    changed = before != after
    active = changed.any(-1)
    right = pred == after
    exact = right.all(-1)
    def rate(x):
        return x.float().mean().item()
    return dict(exact=rate(exact), changed=rate(exact[active]), noop=rate(exact[~active]),
                updated=rate(right[changed]), retained=rate(right[~changed]),
                active_count=int(active.sum()), count=len(active))


@torch.no_grad()
def evaluate(model, bank, test, commands):
    before, after = [x.repeat_interleave(2, 0) for x in test]
    state = lookup(bank, before)
    results = {"copy":metrics(before, after, before)}
    for name, start in [("known", 0), ("paraphrase", 90), ("followup", 92)]:
        cmd = commands[:, start:start+2].flatten(0, 1).repeat(len(state)//(2*len(WORDS)), 1)
        pred = decode(bank, model(state, cmd))
        report = metrics(before, after, pred)
        report["operations"] = {}
        for j, op in enumerate(WORDS):
            subset = [x.view(-1, len(WORDS), 2, x.size(-1))[:, j].flatten(0, 1)
                      for x in (before, after, pred)]
            report["operations"][op] = metrics(*subset)
        results[name] = report
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded-only", action="store_true")
    expanded = parser.parse_args().expanded_only
    root = Path("runs/vjepa02x") if expanded else ROOT
    root.mkdir(exist_ok=True, parents=True)
    encoder = Nano(".ettin").cuda().eval()
    bank = prototypes(encoder)
    actions = embed(encoder, [text for op in WORDS for text in phrases(op)]).view(len(WORDS), 94, -1)
    train, test = map(pairs, states())
    before, after = train
    x, y = lookup(bank, before), lookup(bank, after)
    weights = 1 + 7 * (before != after).float()
    report = dict(gpu=torch.cuda.get_device_name(), revision=REV, steps=STEPS, batch=BATCH,
                  encoder=sum(p.numel() for p in encoder.encoder.parameters()), runs=[])
    for n in ((90,) if expanded else (2, 6, 18, 90)):
        center = actions[:, :n].mean((0, 1))
        commands = normalize(actions - center, dim=-1)
        for seed in (17, 29, 43):
            torch.manual_seed(seed)
            model = OrderPredictor().cuda()
            report["predictor"] = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00015)
            losses = []
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(STEPS):
                idx = torch.randint(len(x), (BATCH,), device=DEVICE)
                variant = torch.randint(n, (BATCH,), device=DEVICE)
                pred = model(x[idx], commands[idx % len(WORDS), variant])
                loss = ((pred-y[idx]).square().sum(-1)*weights[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scheduler.step()
                losses.append(loss.detach())
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            scores = evaluate(model.eval(), bank, test, commands)
            report["runs"].append(dict(variants=n, rows=n*len(x), seed=seed, seconds=elapsed,
                                       first100=torch.stack(losses[:100]).mean().item(),
                                       last100=torch.stack(losses[-100:]).mean().item(), **scores))
            print(n, seed, elapsed, scores["known"]["changed"], scores["paraphrase"]["changed"])
            save_file({**model.state_dict(), "center": center}, root/f"orders-{n}-{seed}.safetensors")
    (root/"results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
