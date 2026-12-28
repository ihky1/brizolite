"""Semantic Transfer, same four-head contract as v8.2."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file,save_file
from safetensors import safe_open
import torch
from torch.nn import functional as F

from experiments.ray83_data import SIZES, WIDTH
from experiments.v81 import Generalist, SEEDS, calibrate, objective

CKPT = Path("checkpoints/ray-v8.3")
PARENT = Path("checkpoints/ray-v8.2")
OUT = Path("runs/v83")


class Semantic(Generalist):
    def restore(self,seed=17):
        path = CKPT/f"ray-{seed}.safetensors"
        weights = load_file(path)
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected checkpoint")
        self.load_state_dict(weights,strict=False)
        with safe_open(path,framework="pt") as f:
            self.temperature = float(f.metadata()["temperature"])
        if not .25<=self.temperature<=5:
            raise ValueError("Invalid temperature")
        return self.eval()


def agreement(scores,y):
    # Align confidence assigned to the correct class even when the answer flips.
    p = ((y*2-1)*scores.float()).sigmoid().reshape(-1,2)
    return (p[:,0]-p[:,1]).square().mean()


def plan(seed):
    rng = np.random.default_rng(seed)
    pools = []
    offset = 0
    for n,unit in zip(SIZES.values(),(2,4,1,1,1),strict=True):
        groups = np.arange(offset,offset+n).reshape(-1,unit)
        rng.shuffle(groups)
        pools.append(groups.reshape(2500,-1))
        offset += n
    return np.hstack(pools)


def run(ds,seed):
    torch.manual_seed(seed)
    model = Semantic()
    path = PARENT/f"prism-{seed}.safetensors"
    weights = load_file(path)
    assert weights.keys()==model.trainable().keys()
    model.load_state_dict(weights,strict=False)
    model.cuda().train()
    params = list(model.trainable().values())
    opt = torch.optim.AdamW([dict(params=model.heads.parameters()),dict(params=[
        p for p in model.base.parameters() if p.requires_grad])],weight_decay=.01,fused=True)
    order = torch.from_numpy(plan(seed)).cuda()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,ids in enumerate(order):
        batch = ds[ids]
        scale = min(1.,(i+1)/100)*(.1+.9*(1-i/len(order)))
        for g,lr in zip(opt.param_groups,(3e-4,3e-5)):
            g["lr"] = scale*lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            s = model(batch[:,:WIDTH]).gather(1,batch[:,WIDTH:WIDTH+1].long()).flatten()
            y = batch[:,-1].float()
            loss = (.35*(objective(s[:256],y[:256],False)+.5*agreement(s[:256],y[:256]))+
                    .25*objective(s[256:416],y[256:416],True)+
                    .10*objective(s[416:496],y[416:496],False)+
                    .12*objective(s[496:512],y[496:512],False)+
                    .18*objective(s[512:],y[512:],False))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if i%500==0:
            print(seed,i,float(loss.detach()))
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert all(torch.isfinite(p).all() for p in params)
    temp = calibrate(model,json.loads(Path("cal.json").read_text()))
    save_file({k:p.detach() for k,p in model.trainable().items()},OUT/f"ray-{seed}.safetensors",
              metadata=dict(temperature=str(temp)))
    return dict(seconds=elapsed,steps=len(order),examples=order.numel(),temperature=temp,
                parent_sha256=sha256(path.read_bytes()).hexdigest(),
                parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in params))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    meta = json.loads(Path("manifest.json").read_text())
    rows = np.fromfile("train.bin",dtype="<u2").reshape(-1,WIDTH+2)
    assert len(rows)==sum(SIZES.values()) and meta["sizes"]==SIZES and sha256(rows).hexdigest()==meta["sha256"]
    assert np.all(rows[640000:1040000,-1].reshape(-1,4)==[1,0,0,0])
    ds = torch.from_numpy(rows.astype(np.int32)).cuda()
    report = dict(gpu=torch.cuda.get_device_name(),data=meta,seeds={})
    for seed in SEEDS:
        report["seeds"][seed] = run(ds,seed)
        print(report["seeds"][seed])
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
