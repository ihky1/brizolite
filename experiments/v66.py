"""Frozen v6.5 teacher. Matched task supervision, distillation and consistency."""
import json
import os
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from brizolite.language65 import CAL, examples
from brizolite.logic61 import worlds
from brizolite.transfer66 import examples as tasks
from experiments.v65 import NanoV3, SEEDS, fit, load, paired, benchmark, replay

BASE = Path("checkpoints/nano-v6.5/semantic")
OUT = Path("runs/v66")
ARMS = ("tasks","kd","full")


def dataset():
    rows = list(tasks()) + list(examples()) + Random(66).sample(replay(),6400)
    assert len({r["id"] for r in rows})==12800
    reserved = {r["state"] for split in (tasks(True),tasks(True,True),examples("test"),examples("cal")) for r in split}
    assert not reserved.intersection(r["state"] for r in rows)
    return rows


def batches(bank,seed,step):
    rng = Random(f"66/{seed}/{step}")
    pairs = list(range(0,6400,2))
    other = list(range(6400,12800))
    rng.shuffle(pairs)
    rng.shuffle(other)
    for i in range(200):
        yield ([bank[k+j] for k in pairs[i*16:i*16+16] for j in (0,1)]
               + [bank[k] for k in other[i*32:i*32+32]])


@torch.no_grad()
def teach(model,bank):
    # Raw teacher logits are cached before any updates. Distill binary closed replay only.
    model.eval()
    for start in range(6400,len(bank),64):
        rows,inputs = zip(*bank[start:start+64])
        for r,z in zip(rows,model(inputs)):
            q = next(iter(r["questions"].values()))
            r["_teacher"] = z[:2].clone() if not q["open_set"] and len(q["criteria"])==2 else None


def objective(losses,z,rows,arm):
    loss = losses.mean()
    if arm=="tasks":
        return loss
    idx = [i for i in range(32,64) if rows[i]["_teacher"] is not None]
    if idx:
        teacher = torch.stack([rows[i]["_teacher"] for i in idx])
        kd = F.kl_div((z[idx,:2]/2).log_softmax(-1),(teacher/2).softmax(-1),reduction="batchmean")*4
        loss = loss+.25*kd
    if arm=="full":
        logp = z[:32,:2].log_softmax(-1)
        p,q = logp[::2],logp[1::2]
        loss = loss+.25*((p.exp()-q.exp())*(p-q)).sum(-1).mean()
    return loss


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows = dataset()
    model = NanoV3("joint",".ettin").cuda()
    training = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,runs={},
                    digest=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    bank = {"train":model.prepare(rows),"dev":model.prepare(load("dev")),
            "criteria":model.prepare(list(paired("dev")))}
    for seed in SEEDS:
        name = f"joint-{seed}.safetensors"
        teach(model.restore(BASE/name),bank["train"])
        training["distilled"] = sum(r["_teacher"] is not None for r in rows[6400:])
        for arm in ARMS:
            folder = OUT/arm
            folder.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(seed)
            model.restore(BASE/name)
            model.yes_no_temperature = 1.
            start = perf_counter()
            history = fit(model,bank,seed,False,batch_fn=batches,objective=objective,arm=arm,lr_scale=.6)
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            save_file({k:v.cpu() for k,v in model.tuning_state().items()},folder/name)
            training["runs"][f"{arm}/{seed}"] = dict(seconds=elapsed,validation=history)
            print(arm,seed,elapsed,flush=True)
    del bank,rows
    (OUT/"training.json").write_text(json.dumps(training,indent=2)+"\n")
    paths = {"v65":BASE,**{arm:OUT/arm for arm in ARMS}}
    extra = [("cal",list(examples("cal"))),("natural",list(examples("test"))),
             ("logic_cal",list(worlds(CAL,"cal"))),("novel",list(tasks(True))),
             ("familiar",list(tasks(True,True)))]
    (OUT/"results.json").write_text(json.dumps(benchmark(model,paths,extra),indent=2)+"\n")


if __name__=="__main__":
    main()
