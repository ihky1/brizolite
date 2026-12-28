"""Two matched continuation runs with fresh on-policy replay every epoch."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from experiments.prism08_data import ROOT, history, inventory, volumes
from experiments.prism08_demo import Language, apply_event
from experiments.prism09_data import expanded
from experiments.vprism08 import data, predictions, metrics, choose

OUT = Path("runs/vprism09")
CKPT = Path("checkpoints/prism-v0.9")


def replay(model, scenes, human, epoch):
    """Retain executable teacher actions on altered states with unchanged referents."""
    states = [volumes(s["initial_env"]) for s in scenes]
    past = [""] * len(scenes)
    extra = []
    for t in range(5):
        rows = [dict(human[5*i+t], objects=inventory(state), past=past[i])
                for i, state in enumerate(states)]
        pred = predictions(model, data(model, rows))
        for i, (row, p) in enumerate(zip(rows, pred, strict=True)):
            gold = human[5*i+t]
            assert scenes[i]["identifier"] == gold["id"] and gold["t"] == t
            ids = gold["label"][1:]
            if (row["objects"] != gold["objects"] and row["past"] == gold["past"]
                    and all(row["objects"][j] == gold["objects"][j] for j in ids)
                    and apply_event(states[i], gold["label"]) is not None):
                extra.append(row)
            nxt = None if p["bad"] else apply_event(states[i], p["pred"])
            if nxt is not None:
                states[i] = nxt
                past[i] = history(row["text"], p["pred"])
    rng = Random(17 + epoch)
    rng.shuffle(extra)
    # Pad the replay budget with clean examples, never duplicate rare errors.
    return (extra + rng.sample(human, 4096))[:4096], len(extra)


def combine(base, extra):
    """Align independent tokenizer batches including attention and span masks."""
    width = max(base[0].size(1), extra[0].size(1))
    def pad(x):
        return F.pad(x, (0, width - x.size(1)))
    return [torch.cat((pad(a), pad(b))) for a,b in zip(base[:3], extra[:3], strict=True)] + [
        torch.cat((base[3], extra[3]))]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    blob = (ROOT / "ground.json").read_bytes()
    digest = sha256(blob).hexdigest()
    assert digest == "57d5d2a77cc36c1995e98db26acebb3f28b6a8f36496365ce88fc849960c9f1d"
    rows = json.loads(blob)
    scenes = json.loads((ROOT / "train.json").read_text())
    human = [r for r in rows["train"] if r["kind"] == "alchemy"]
    report = dict(gpu=torch.cuda.get_device_name(), digest=digest, seed=17)
    for name in ("repeat", "expanded"):
        torch.manual_seed(17)
        model = Language().model.cuda()
        params = {k:p for k,p in model.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW([
            dict(params=[v for k,v in params.items() if not k.startswith("encoder.")], lr=.0004),
            dict(params=[v for k,v in params.items() if k.startswith("encoder.")], lr=3e-5)
        ], fused=True)
        base = expanded(rows["train"], name == "expanded")
        size = len(base) + 4096
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ((size+63)//64)*2, eta_min=3e-6)
        gen = torch.Generator(device="cuda").manual_seed(17)
        counts, hashes = [], []
        start = perf_counter()
        train = data(model, base)
        for epoch in range(2):
            more, count = replay(model, scenes, human, epoch)
            counts.append(count)
            hashes.append(sha256(json.dumps(base+more, sort_keys=True).encode()).hexdigest())
            ds = combine(train, data(model, more))
            model.train()
            for idx in torch.randperm(size, generator=gen, device="cuda").split(64):
                x,m,g,y = (v[idx] for v in ds)
                op,ptr = model(x,m,g)
                loss = F.cross_entropy(op,y[:,0]) + F.cross_entropy(ptr.transpose(1,2),y[:,1:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
            print(name, epoch, count, loss.item())
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        threshold = choose(rows["dev"], predictions(model, data(model, rows["dev"])))
        result = metrics(rows["test"], predictions(model, data(model, rows["test"])), threshold)
        result.update(seconds=elapsed, threshold=threshold, epoch_size=size, replay=counts,
                      hashes=hashes, trainable=sum(p.numel() for p in params.values()),
                      parameters=sum(p.numel() for p in model.parameters()))
        report[name] = result
        save_file({k:p.detach() for k,p in params.items()}, OUT/f"{name}.safetensors")
        print(name, result["human"])
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
