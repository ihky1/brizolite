"""Semantic Abstraction. Explicit rank-mention supervision, replay and distillation."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from experiments.ray_v95 import Hybrid, train_loss, SEEDS, candidates,evaluate
from experiments.ray_v94 import Decomposer

OUT = Path("runs/ray96-model")
CKPT = Path("checkpoints/ray-v9.6")
ARMS = ("abstract","no_kd")


class Abstract(Hybrid):
    def __init__(self,mode="abstract",seed=17):
        super().__init__("hybrid",seed)
        Hybrid.restore(self,seed)
        self.mode = mode
        self.heads["bind"] = nn.Linear(128,4)
        self.heads["inject"] = nn.Linear(4,128,bias=False)
        nn.init.zeros_(self.heads.inject.weight)

    def restore(self,seed=17):
        state = load_file(CKPT/f"{self.mode}-{seed}.safetensors")
        if state.keys()!=self.trainable().keys():
            raise ValueError("Unexpected weights")
        self.load_state_dict(state,strict=False)
        return self.eval()

    def forward(self,x,extra=False):
        mask = x.ne(self.tok.pad_token_id)
        h = self.base(input_ids=x,attention_mask=mask).last_hidden_state
        z = self.heads.project(h)
        bind = self.heads.bind(z).float().masked_fill(~mask[:,:,None],-1e9).amax(1)
        scores = torch.cat((self.heads.slots(z),self.heads.queries(z)),-1)
        w = scores.float().masked_fill(~mask[:,:,None],-1e9).softmax(1)
        slots = w.transpose(1,2)@z
        slots = slots+self.heads.inject(bind.sigmoid())[:,None,:]
        out = self.heads.out(slots[:,:11]),self.heads.bit(slots[:,11:]).squeeze(-1)
        return (*out,bind,slots[:,:4].flatten(1)) if extra else out


def contrast(z,masks):
    z = F.normalize(z.float(),dim=-1)
    sim = z@z.T/.1
    idx = torch.arange(len(z),device=z.device)
    allowed = (masks[:,None]!=masks[None,:]) | ((idx^1)[:,None]==idx[None,:])
    return F.cross_entropy(sim.masked_fill(~allowed,-1e9),idx^1)


def distill(s,t,keep):
    return 4*(F.kl_div((s/2).log_softmax(-1),(t/2).softmax(-1),reduction="none").sum(-1).mean(1)*keep).mean()


def run(mode,seed,rows):
    torch.manual_seed(seed)
    net = Abstract(mode,seed).cuda().train()
    x = net.tok([q for q,_ in rows],padding=True,return_tensors="pt").input_ids.cuda()
    y = torch.tensor([p for _,p in rows],device="cuda")
    mask = torch.tensor([evaluate(p) for _,p in rows],device="cuda")
    index = torch.arange(len(rows),device="cuda")
    new = (index%8>=4)&(index<64000)
    bits = ((mask[:,None]>>torch.arange(4,device="cuda"))&1).float()
    mentions = (y[:,:,None]==torch.arange(1,5,device="cuda")).any(1).float()
    bank = candidates("cuda")
    teacher_seconds = 0.
    if mode=="abstract":
        start = perf_counter()
        teacher = Decomposer("parser",seed).restore(seed).cuda().eval()
        with torch.no_grad():
            logits = torch.cat([teacher(batch) for batch in x.split(256)])
        keep = (index<64000)&(index%40>=4)&(logits.argmax(-1)==y).all(1)
        del teacher
        torch.cuda.synchronize()
        teacher_seconds = perf_counter()-start
    torch.manual_seed(seed)
    opt = torch.optim.AdamW([dict(params=net.heads.parameters()),dict(params=[
        p for p in net.base.parameters() if p.requires_grad])],weight_decay=.01,fused=True)
    rng = np.random.default_rng(seed)
    pre = np.stack([rng.permutation(4000)[:,None]*4+np.arange(4)+64000 for _ in range(2)])
    main = np.stack([rng.permutation(len(rows)//4)[:,None]*4+np.arange(4) for _ in range(4)])
    order = torch.from_numpy(np.concatenate([pre.reshape(-1,128),main.reshape(-1,128)])).cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,idx in enumerate(order):
        for g,lr in zip(opt.param_groups,(.0006,.000025)):
            g["lr"] = lr*min(1,(i+1)/100)*(1-.9*i/len(order))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            s,b,bind,z = net(x[idx],True)
        s,b = s.float(),b.float()
        aux = F.binary_cross_entropy_with_logits(bind,mentions[idx],reduction="none").mean(1)
        loss = .2*(aux*(idx>=64000)).mean()
        if i<250:
            loss = loss+contrast(z,mask[idx])
        else:
            loss = loss+train_loss(s,b,y[idx],mask[idx],new[idx],"hybrid",bank,bits[idx])
            invariance = (1-F.cosine_similarity(z[::2].float(),z[1::2].float()))
            loss = loss+.2*(invariance*(idx[::2]>=64000)).mean()
            if mode=="abstract":
                loss = loss+.5*distill(s,logits[idx],keep[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert torch.isfinite(loss)
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/f"{mode}-{seed}.safetensors")
    return dict(seconds=elapsed,teacher_seconds=teacher_seconds,teacher_rows=int(keep.sum()) if mode=="abstract" else 0,
                steps=len(order),peak=torch.cuda.max_memory_allocated(),total=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in net.trainable().values()))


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
