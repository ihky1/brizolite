"""Semantic Logic: marginalize short candidate programs by truth mask."""
from pathlib import Path
from hashlib import sha256
import json
from time import perf_counter
from itertools import product
import torch
from torch.nn import functional as F
import numpy as np
from safetensors.torch import load_file,save_file
from experiments.ray_v92 import Decomposer as Base, SEEDS
from experiments.ray94_data import program, evaluate, SHAPES

OUT = Path("runs/ray94-model")
CKPT = Path("checkpoints/ray-v9.4")
ARMS = ("parser","slots","direct")


class Decomposer(Base):
    def __init__(self,mode,seed=17):
        super().__init__("parser" if mode=="slots" else mode,seed)
        self.mode = mode

    def restore(self,seed=17):
        weights = load_file(CKPT/f"{self.mode}-{seed}.safetensors")
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected weights")
        self.load_state_dict(weights,strict=False)
        return self.eval()


def candidates(device):
    codes = [program(a,b,k) for a,b,k in product(range(1,7),range(1,7),range(len(SHAPES)))]
    rows = torch.tensor([p+[0]*(5-len(p)) for p in codes],device=device)
    table = F.one_hot(rows,11).flatten(1).float()
    answers = F.one_hot(torch.tensor([evaluate(p) for p in codes],device=device),16).float()
    return table,answers


def semantic_loss(logits,gold,bank):
    # All programs end by slot five. Remaining PAD logits cancel.
    table,answers = bank
    likelihood = (logits[:,:5].flatten(1)@table.T).softmax(1)
    mass = (likelihood@answers).gather(1,gold[:,None]).squeeze(1)
    return -mass.clamp_min(1e-12).log()


def objective(s,y,mask,new,arm,bank,bits):
    if arm=="direct":
        scores = s.sigmoid().unsqueeze(1)
        loss = F.binary_cross_entropy_with_logits(s,bits)
    else:
        scores = s.softmax(-1)
        loss = F.cross_entropy(s.flatten(0,1),y.flatten())
        if arm=="parser":
            loss = loss+.12*(semantic_loss(s,mask,bank)*new).mean()
    same = (scores[::2]-scores[1::2]).square().sum(-1).mean()
    distance = (scores[::4]-scores[2::4]).square().sum(-1).amax(1)
    contrast = (F.relu(.5-distance)*new[::4]).mean()
    return loss+.3*same+.1*contrast


def run(mode,seed,rows):
    torch.manual_seed(seed)
    net = Decomposer(mode,seed).cuda().train()
    x = net.tok([q for q,_ in rows],padding=True,return_tensors="pt").input_ids.cuda()
    y = torch.tensor([p for _,p in rows],device="cuda")
    mask = torch.tensor([evaluate(p) for _,p in rows],device="cuda")
    new = torch.arange(len(rows),device="cuda")%8>=4
    bits = ((mask[:,None]>>torch.arange(4,device="cuda"))&1).float()
    bank = candidates("cuda")
    opt = torch.optim.AdamW([dict(params=net.heads.parameters()),dict(params=[
        p for p in net.base.parameters() if p.requires_grad])],weight_decay=.01,fused=True)
    rng = np.random.default_rng(seed)
    order = torch.from_numpy(np.stack([rng.permutation(len(rows)//4)[:,None]*4+np.arange(4)
                                       for _ in range(5)]).reshape(-1,128)).cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,idx in enumerate(order):
        for g,lr in zip(opt.param_groups,(.002,.00008)):
            g["lr"] = lr*min(1,(i+1)/100)*(1-.9*i/len(order))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            s = net(x[idx])
        loss = objective(s.float(),y[idx],mask[idx],new[idx],mode,bank,bits[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert torch.isfinite(loss)
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/f"{mode}-{seed}.safetensors")
    return dict(seconds=elapsed,steps=len(order),peak=torch.cuda.max_memory_allocated(),
                total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.trainable().values()))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    blob = Path("rows.json").read_bytes()
    rows = json.loads(blob)
    report = dict(gpu=torch.cuda.get_device_name(),sha256=sha256(blob).hexdigest(),seeds={})
    for seed in SEEDS:
        report["seeds"][seed] = {}
        for arm in ARMS:
            stats = run(arm,seed,rows)
            report["seeds"][seed][arm] = stats
            print(seed,arm,stats)
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
