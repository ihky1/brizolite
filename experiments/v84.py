"""Rule Understanding, same four-head contract as v8.3."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file,save_file
from safetensors import safe_open
import torch
from torch.nn import functional as F

from experiments.ray84_data import WIDTH
from experiments.v81 import Generalist, SEEDS, calibrate, objective

CKPT = Path("checkpoints/ray-v8.4")
PARENT = Path("checkpoints/ray-v8.3")
OUT = Path("runs/v84")


class Rules(Generalist):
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


from transformers import AutoModelForSequenceClassification, AutoTokenizer


@torch.no_grad()
def teach(path):
    model = AutoModelForSequenceClassification.from_pretrained(path,torch_dtype=torch.bfloat16).cuda().eval()
    tok = AutoTokenizer.from_pretrained(path)
    assert model.config.id2label[2].lower()=="entailment"
    print("teacher",sum(p.numel() for p in model.parameters()))
    chunks = []
    with open("teacher.jsonl") as stream:
        from itertools import islice
        while lines := list(islice(stream,256)):
            a,b = zip(*(json.loads(line) for line in lines))
            x = tok(list(a),list(b),padding=True,truncation=True,max_length=112,return_tensors="pt").to("cuda")
            chunks.append(model(**x).logits.float().softmax(-1)[:,2])
            if len(chunks)%400==0:
                print("teacher pairs",len(chunks)*256)
    out = torch.cat(chunks)
    assert len(out)==64000 and torch.isfinite(out).all()
    return out


def group_loss(s,y):
    logits = s.float().reshape(-1,2,4)
    gold = y.reshape_as(logits)
    count = (logits.sigmoid().sum(-1)-gold.sum(-1)).square().mean()
    delta = logits[:,0]-logits[:,1]
    change = gold[:,0]-gold[:,1]
    contrast = (F.softplus(-delta*change)*change.abs()).mean()
    return objective(s,y,False)+.2*count+.4*contrast


def plan(seed):
    r = np.random.default_rng(seed)
    groups = (r.permutation(64000)[:,None]*8+np.arange(8)).reshape(1000,-1)
    return np.hstack([groups,*[lo+r.permutation(n).reshape(1000,-1)
                               for lo,n in [(512000,64000),(576000,64000),(640000,64000),
                                            (704000,32000),(736000,64000)]]])


def run(ds,soft,seed):
    torch.manual_seed(seed)
    model = Rules()
    path = PARENT/f"ray-{seed}.safetensors"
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
            target = .6*y[512:576]+.4*soft[ids[512:576]-512000]
            loss = (.50*group_loss(s[:512],y[:512])+.10*objective(s[512:576],target,False)
                    +.40*objective(s[576:],y[576:],False))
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
    assert len(rows)==800000 and sha256(rows).hexdigest()==meta["sha256"]
    assert sha256(Path("teacher.jsonl").read_bytes()).hexdigest()==meta["teacher"]
    start = perf_counter()
    soft = teach("/teacher")
    meta.update(teacher_seconds=perf_counter()-start,teacher_pairs=len(soft))
    ds = torch.from_numpy(rows.astype(np.int32)).cuda()
    report = dict(gpu=torch.cuda.get_device_name(),data=meta,seeds={})
    for seed in SEEDS:
        report["seeds"][seed] = run(ds,soft,seed)
        print(report["seeds"][seed])
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
