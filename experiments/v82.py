"""Paired continuation from v8.1. Replay, curriculum, L2-SP and two-task PCGrad."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from experiments.ray82_data import OLD, PRIOR, SIZES, WIDTH
from experiments.v81 import Generalist, SEEDS, objective, calibrate

CKPT = Path("checkpoints/ray-v8.2")
OUT = Path("runs/v82")
SIZE = 800
CUT = 4500000
ARMS = ("control","prism")


class Preserved(Generalist):
    def restore(self,seed=17,arm="prism"):
        from safetensors import safe_open
        if arm not in ARMS:
            raise ValueError(arm)
        path = CKPT/f"{arm}-{seed}.safetensors"
        weights = load_file(path)
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected parameter names")
        self.load_state_dict(weights,strict=False)
        with safe_open(path,framework="pt") as f:
            self.temperature = float(f.metadata()["temperature"])
        if not .25<=self.temperature<=5:
            raise ValueError("Invalid temperature")
        return self.eval()


def pcgrad(left,right):
    """Project both conflicting gradients against the original other gradient."""
    dot = left.dot(right)
    overlap = dot.clamp_max(0)
    a = 1-overlap/left.dot(left).clamp_min(1e-20)
    b = 1-overlap/right.dot(right).clamp_min(1e-20)
    return (a*left+b*right)*.5, dot<0


def plan(seed,lengths=None):
    rng = np.random.default_rng(seed)
    def split(lo,n,unit):
        rows = np.arange(lo,lo+n).reshape(-1,unit)
        rng.shuffle(rows)
        if lengths is not None and lo<OLD:
            rows = rows[np.argsort(lengths[rows].max(1)//16,kind="stable")]
        return rows.reshape(-1,SIZE)
    # Keep ranking groups intact. Every step mixes one old and one new minibatch.
    rank = split(500000,1400000,4)
    other = np.vstack((split(0,500000,1),split(1900000,3100000,1)))
    old = np.vstack((rank,other))
    rng.shuffle(old)
    pools = [split(OLD+i*1500000,1500000,unit) for i,unit in enumerate((4,32,4))]
    stages = []
    for stage in range(3):
        # A quarter-million rows is not a multiple of 800, so use 312 batches.
        blocks = []
        for j,pool in enumerate(pools):
            n = 1251 if j==stage else 312
            blocks.append(pool[:n])
            pools[j] = pool[n:]
        section = np.vstack(blocks)
        rng.shuffle(section)
        stages.append(section)
    new = np.vstack([*stages,split(OLD+CUT,500000,8)])
    return old,new


def teacher_scores(groups,model,verify):
    from experiments.prism08_data import inventory
    from experiments.vprism10 import logits,options
    rows = [dict(objects=inventory(g["state"]),text=g["text"],past=g["past"]) for g in groups]
    features,base = [],[]
    for g,scores in zip(groups,logits(model,rows),strict=True):
        candidates = {tuple(act):(lp,feat) for lp,act,_,feat in options(g["state"],g["text"],scores)}
        for act in g["acts"]:
            lp,feat = candidates[tuple(act)]
            features.append(feat)
            base.append(lp)
    device = next(model.parameters()).device
    checks = verify(torch.tensor(features,dtype=torch.float32,device=device))[:,0]
    scores = torch.tensor(base,device=device)+.25*F.logsigmoid(checks)
    return scores.view(-1,8)


@torch.no_grad()
def teach():
    from experiments.prism10_demo import Search
    from itertools import islice
    prism = Search()
    model,verify = prism.model.cuda().eval(),prism.head.cuda().eval()
    pieces = []
    with open("actions.jsonl") as stream:
        while lines:=list(islice(stream,128)):
            pieces.append(teacher_scores([json.loads(line) for line in lines],model,verify))
    scores = torch.cat(pieces)
    assert scores.shape==(62500,8) and torch.isfinite(scores).all()
    return (scores/2).softmax(1),float((scores.argmax(1)==0).float().mean())


def action_loss(scores,y,soft=None):
    logits = scores.view(-1,8)
    gold = y.view(-1,8)
    hard = .5*F.binary_cross_entropy_with_logits(scores,y)+.5*F.cross_entropy(logits,gold)
    if soft is None:
        return hard
    kl = F.kl_div(F.log_softmax(logits.float()/2,dim=1),soft,reduction="batchmean")
    return .75*hard+.25*4*kl


def read_data():
    manifest = json.loads(Path("extra.json").read_text())
    assert manifest["replay_sha256"]==PRIOR and manifest["sizes"]==SIZES
    assert sha256(Path("actions.jsonl").read_bytes()).hexdigest()==manifest["actions_sha256"]
    ds = torch.empty((2*OLD,WIDTH+2),device="cuda",dtype=torch.int32)
    for i,(path,digest) in enumerate([("train.bin",PRIOR),("extra.bin",manifest["sha256"])]):
        raw = np.memmap(path,dtype="<u2",mode="r",shape=(OLD,WIDTH+2))
        assert sha256(raw).hexdigest()==digest
        for start in range(0,OLD,100000):
            ds[i*OLD+start:i*OLD+start+100000].copy_(torch.from_numpy(raw[start:start+100000].astype(np.int32)))
    assert (ds[OLD+CUT:,-1].view(-1,8)==torch.tensor([1,0,0,0,0,0,0,0],device="cuda")).all()
    return manifest,ds


def run(ds,soft,seed):
    torch.manual_seed(seed)
    model = Generalist().restore(seed).cuda().train()
    opt = torch.optim.AdamW([dict(params=model.heads.parameters(),lr=2e-4),
                             dict(params=[p for p in model.base.parameters() if p.requires_grad],lr=2e-5)],
                            weight_decay=0.,fused=True)
    origin = torch.cat([p.detach().flatten() for p in model.trainable().values()])
    lengths = ds[:,:WIDTH].ne(model.tok.pad_token_id).sum(1).cpu().numpy()
    old,new = plan(seed,lengths)
    rank = (old[:,0]>=500000)&(old[:,0]<1900000)
    def widths(batch):
        return ((lengths[batch].max(1)+15)//16)*16
    widths_old,widths_new = widths(old),widths(new)
    left,right = [torch.as_tensor(x,device="cuda") for x in (old,new)]
    def phase(net,optimizer,start,end,kd):
        params = list(net.trainable().values())
        conflicts = torch.zeros((),device="cuda")
        started = perf_counter()
        def grad(ids,cap,ranking=False,actions=False):
            batch = ds[ids]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                scores = net(batch[:,:cap]).gather(1,batch[:,WIDTH:WIDTH+1].long()).flatten()
                y = batch[:,-1].float()
                if actions:
                    hints = soft[(ids[::8]-OLD-CUT)//8] if kd else None
                    loss = action_loss(scores,y,hints)
                else:
                    loss = objective(scores,y,ranking)
            deriv = torch.autograd.grad(loss,params)
            return torch.cat([g.flatten() for g in deriv])
        for i in range(start,end):
            scale = min(1.,(i+1)/200)*(.4+.6*(1-i/len(old)))
            for group,base in zip(optimizer.param_groups,(2e-4,2e-5)):
                group["lr"] = scale*base
            optimizer.zero_grad(set_to_none=True)
            a = grad(left[i],int(widths_old[i]),ranking=rank[i])
            b = grad(right[i],int(widths_new[i]),actions=i>=CUT//SIZE)
            merged,conflict = pcgrad(a,b)
            conflicts += conflict
            # Proximal penalty to the fixed parent, applied after projection.
            merged.add_(torch.cat([p.detach().flatten() for p in params])-origin,alpha=.01)
            offset = 0
            for p in params:
                p.grad = merged[offset:offset+p.numel()].view_as(p)
                offset += p.numel()
            torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
            if i%1000==0:
                print(seed,i,round(perf_counter()-started,1),int(conflicts))
        assert torch.isfinite(merged).all()
        torch.cuda.synchronize()
        return dict(steps=end-start,examples=(end-start)*2*SIZE,seconds=perf_counter()-started,
                    conflicts=int(conflicts))
    cut = CUT//SIZE
    stats = dict(prefix=phase(model,opt,0,cut,False))
    print(seed,stats)
    weights = {k:p.detach().clone() for k,p in model.trainable().items()}
    moments = deepcopy(opt.state_dict())
    state = torch.cuda.get_rng_state()
    for arm in ARMS:
        if arm=="prism":
            model.load_state_dict(weights,strict=False)
            opt.load_state_dict(moments)
            model.train()
        torch.cuda.set_rng_state(state)
        info = phase(model,opt,cut,len(old),arm=="prism")
        temp = calibrate(model,json.loads(Path("cal.json").read_text()))
        assert info["examples"]+stats["prefix"]["examples"]==10000000
        info["temperature"] = temp
        stats[arm] = info
        save_file({k:p.detach() for k,p in model.trainable().items()},OUT/f"{arm}-{seed}.safetensors",
                  metadata=dict(temperature=str(temp)))
        print(seed,arm,info)
    return stats


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    manifest,ds = read_data()
    start = perf_counter()
    soft,accuracy = teach()
    report = dict(gpu=torch.cuda.get_device_name(),data=manifest,seeds={},teacher_seconds=perf_counter()-start,
                  teacher_top1=accuracy,teacher_groups=len(soft))
    print("teacher",report["teacher_seconds"],accuracy)
    for seed in SEEDS:
        report["seeds"][seed] = run(ds,soft,seed)
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
