"""Two matched 17M models with a four-object decision contract."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from experiments.v81 import Generalist,SEEDS
from experiments.ray9_data import parse,pack

CKPT = Path("checkpoints/ray-v9")
OUT = Path("runs/ray9-model")
ARMS = ("joint","executor")


def execute(rule,objects,values):
    # Numeric order is supplied by the parser. Learn a comparison sharpness per object pair.
    scale = objects.float().mean(-1)
    strength = 1+5*torch.sigmoid((scale[:,:,None]+scale[:,None,:])*.5)
    delta = values[:,None,:].float()-values[:,:,None].float()
    rank = (strength*delta).sigmoid().sum(-1)-.5
    distances = (rank[:,:,None]-torch.arange(4,device=rank.device)).square()
    binding = (-5*distances).softmax(-1)
    return (binding*rule.float()[:,None,:]).sum(-1),binding


class Decision(Generalist):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        parent = self.heads["classification"]
        self.heads = nn.ModuleDict({"classification":parent})
        parent[-1] = nn.Linear(64,4)

    def forward(self,ids,values):
        batch,n,width = ids.shape
        ids = ids.reshape(-1,width)
        mask = ids.ne(self.tok.pad_token_id)
        h = self.base(input_ids=ids,attention_mask=mask).last_hidden_state
        avg = (h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        out = self.heads["classification"](torch.cat((h[:,0],avg),1)).reshape(batch,n,4)
        if self.arm=="joint":
            return out.mean(-1)
        return execute(out[:,0],out[:,1:],values)[0]

    def restore(self,seed=17):
        weights = load_file(CKPT/f"{self.arm}-{seed}.safetensors")
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Invalid v9 checkpoint")
        self.load_state_dict(weights,strict=False)
        return self.eval()

    @torch.inference_mode()
    def score(self,doc,rule,check=True):
        names,_ = parse(doc)
        rows = [(doc,rule,[0]*4)]
        if check:
            rows.append(("Scores: "+", ".join(reversed(doc[8:].split(", "))),rule,[0]*4))
        ids,x,_ = pack(self.tok,rows,self.arm)
        device = next(self.parameters()).device
        logits = self(torch.as_tensor(ids,device=device),torch.as_tensor(x,device=device))
        return dict(scores=dict(zip(names,logits[0].sigmoid().tolist())),
                    consistent=bool(((logits[0]>=0)==(logits[1].flip(0)>=0)).all()) if check else None)


def run(arm,seed,values,labels):
    torch.manual_seed(seed)
    net = Decision(arm)
    path = Path(f"checkpoints/ray-v8.4/ray-{seed}.safetensors")
    parent = load_file(path)
    shared = {k:parent[k] for k in net.trainable() if not k.startswith("heads.classification.3.")}
    net.load_state_dict(shared,strict=False)
    net.cuda().train()
    blob = Path(arm+".bin").read_bytes()
    ids = torch.from_numpy(np.frombuffer(blob,dtype="<u2").reshape(len(labels),4 if arm=="joint" else 5,-1).astype("int32")).cuda()
    opt = torch.optim.AdamW([dict(params=net.heads.parameters()),dict(params=[
        p for p in net.base.parameters() if p.requires_grad])],weight_decay=.01,fused=True)
    order = np.random.default_rng(seed).permutation(len(labels)//2)
    order = torch.from_numpy((order[:,None]*2+np.arange(2)).reshape(-1,128)).cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,idx in enumerate(order):
        for g,lr in zip(opt.param_groups,(.001,.00005)):
            g["lr"] = lr*min(1,(i+1)/50)*(1-.8*i/len(order))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            s = net(ids[idx],values[idx]).float()
            y = labels[idx]
            count = (s.sigmoid().sum(1)-y.sum(1)).square().mean()
            change = y[::2]-y[1::2]
            contrast = (F.softplus(-(s[::2]-s[1::2])*change)*change.abs()).mean()
            loss = F.binary_cross_entropy_with_logits(s,y)+.2*count+.4*contrast
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert torch.isfinite(loss)
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/f"{arm}-{seed}.safetensors")
    return dict(seconds=elapsed,steps=len(order),peak_bytes=torch.cuda.max_memory_allocated(),
                digest=sha256(blob).hexdigest(),parent=sha256(path.read_bytes()).hexdigest(),
                parameters=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.trainable().values()))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows = json.loads(Path("rows.json").read_text())
    values = torch.tensor([parse(doc)[1] for doc,_,_ in rows],device="cuda")
    labels = torch.tensor([y for _,_,y in rows],device="cuda",dtype=torch.float32)
    report = dict(gpu=torch.cuda.get_device_name(),groups=len(rows),seeds={})
    for seed in SEEDS:
        report["seeds"][seed] = {}
        for arm in ARMS:
            stats = run(arm,seed,values,labels)
            report["seeds"][seed][arm] = stats
            print(seed,arm,stats)
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
