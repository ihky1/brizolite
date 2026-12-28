"""One contextual pass, distinct attentions for program and rank decisions."""
from pathlib import Path
from hashlib import sha256
import json
from time import perf_counter
import torch
from torch import nn
import numpy as np
from safetensors.torch import load_file,save_file
from experiments.ray_v92 import Decomposer as Base, decode, SEEDS
from experiments.ray_v94 import candidates, objective, evaluate

OUT = Path("runs/ray95-model")
CKPT = Path("checkpoints/ray-v9.5")
ARMS = ("hybrid","independent")


class Hybrid(Base):
    def __init__(self,mode="hybrid",seed=17):
        super().__init__("parser",seed)
        self.mode = mode
        self.heads["queries"] = nn.Linear(128,4)
        self.heads["bit"] = nn.Linear(128,1)

    def restore(self,seed=17):
        weights = load_file(CKPT/f"{self.mode}-{seed}.safetensors")
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected weights")
        self.load_state_dict(weights,strict=False)
        return self.eval()

    def forward(self,x):
        mask = x.ne(self.tok.pad_token_id)
        h = self.base(input_ids=x,attention_mask=mask).last_hidden_state
        z = self.heads.project(h)
        scores = torch.cat((self.heads.slots(z),self.heads.queries(z)),-1)
        w = scores.float().masked_fill(~mask[:,:,None],-1e9).softmax(1)
        slots = w.transpose(1,2)@z
        return self.heads.out(slots[:,:11]),self.heads.bit(slots[:,11:]).squeeze(-1)

    @torch.inference_mode()
    def predict(self,texts):
        ids = self.tok(texts,padding=True,return_tensors="pt").input_ids.to(next(self.parameters()).device)
        s,b = self(ids)
        paths = decode(s)
        prob = s.softmax(-1).gather(2,torch.tensor(paths,device=s.device)[:,:,None]).squeeze(-1)
        logic = prob.amin(1).tolist()
        direct = b.abs().sigmoid().amin(1).tolist()
        return [combine(p,ps,l,d) for p,ps,l,d in zip(paths,b.sigmoid().tolist(),logic,direct)]

    def infer(self,texts,constrained=True):
        if not constrained:
            raise ValueError("Hybrid requires constrained decoding")
        return [(r["forced"],None) for r in self.predict(texts)]


def combine(path,probs,l,d):
    a = evaluate(path)
    b = sum(1<<i for i,p in enumerate(probs) if p>=.5)
    forced = b if d>=.9 and l<.6 else a
    accepted = a==b and l>=.6 and d>=.75
    return dict(parser=a,direct=b,forced=forced,answer=forced if accepted else None,
                logic_score=l,direct_score=d,probs=probs)


def consistency(s,b,new,bank):
    # Marginal probability of each rank under the short-program bank.
    table,answers = bank
    seq = (s[:,:5].flatten(1)@table.T).softmax(1)
    bits = ((torch.arange(16,device=b.device)[:,None]>>torch.arange(4,device=b.device))&1).float()
    return (((seq@answers@bits-b.sigmoid())**2).mean(1)*new).mean()


def train_loss(s,b,y,mask,new,mode,bank,bits):
    parser = objective(s,y,mask,new,"parser",bank,bits)
    direct = objective(b,y,mask,new,"direct",bank,bits)
    loss = parser+.5*direct
    if mode=="hybrid":
        loss = loss+.5*consistency(s,b,new,bank)
    return loss
def run(mode,seed,rows):
    torch.manual_seed(seed)
    net = Hybrid(mode,seed).cuda().train()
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
            s,b = net(x[idx])
        loss = train_loss(s.float(),b.float(),y[idx],mask[idx],new[idx],mode,bank,bits[idx])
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
