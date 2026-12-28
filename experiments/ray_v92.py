"""Ettin with eleven program slots and constrained postfix decoding."""
from pathlib import Path
import json
from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

from experiments.ray_v9 import Decision, SEEDS
from experiments.ray91_data import evaluate,VOCAB

CKPT = Path("checkpoints/ray-v9.2")
OUT = Path("runs/ray92-model")
ARMS = ("parser",)


class Decomposer(Decision):
    def __init__(self,mode,seed=17):
        super().__init__("executor")
        self.mode = mode
        Decision.restore(self,seed)
        self.heads = nn.ModuleDict(dict(project=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU()),
                                        slots=nn.Linear(128,11),out=nn.Linear(128,len(VOCAB) if mode=="parser" else 1)))

    def forward(self,x):
        mask = x.ne(self.tok.pad_token_id)
        h = self.base(input_ids=x,attention_mask=mask).last_hidden_state
        z = self.heads.project(h)
        weights = self.heads.slots(z).float().masked_fill(~mask[:,:,None],-1e9).softmax(1)
        slots = weights.transpose(1,2)@z
        if self.mode=="direct":
            return self.heads.out(slots[:,:4]).squeeze(-1)
        return self.heads.out(slots)

    def restore(self,seed=17):
        state = load_file(CKPT/f"{self.mode}-{seed}.safetensors")
        assert state.keys()==self.trainable().keys()
        self.load_state_dict(state,strict=False)
        return self.eval()

    @torch.inference_mode()
    def infer(self,texts,constrained=True):
        ids = self.tok(texts,padding=True,return_tensors="pt").input_ids
        logits = self(ids)
        if self.mode=="direct":
            return [(sum(1<<i for i,b in enumerate(row) if b),None) for row in (logits>=0).tolist()]
        return [(evaluate(p),[VOCAB[t] for t in p if t]) for p in (decode(logits) if constrained else logits.argmax(-1).tolist())]


def decode(logits):
    """Viterbi over stack height. -1 is the absorbing padding state."""
    results = []
    for row in logits.detach().cpu().tolist():
        states = {0:(0.,[])}
        for scores in row:
            nxt = {}
            atom = max(range(1,7),key=scores.__getitem__)
            binary = max(range(8,11),key=scores.__getitem__)
            for h,(score,path) in states.items():
                actions = [(0,-1)] if h in (-1,1) else []
                if h>=0:
                    actions.append((atom,h+1))
                if h>=1:
                    actions.append((7,h))
                if h>=2:
                    actions.append((binary,h-1))
                for token,height in actions:
                    value = score+scores[token]
                    if height not in nxt or value>nxt[height][0]:
                        nxt[height] = value,path+[token]
            states = nxt
        results.append(max(v for h,v in states.items() if h in (-1,1))[1])
    return results


def run(mode,seed,rows):
    torch.manual_seed(seed)
    net = Decomposer(mode,seed).cuda().train()
    x = net.tok([q for q,_ in rows],padding=True,return_tensors="pt").input_ids.cuda()
    y = torch.tensor([p for _,p in rows],device="cuda")
    opt = torch.optim.AdamW([dict(params=net.heads.parameters()),dict(params=[
        p for p in net.base.parameters() if p.requires_grad])],weight_decay=.01,fused=True)
    rng = np.random.default_rng(seed)
    order = torch.from_numpy(np.stack([(rng.permutation(len(rows)//2)[:,None]*2+np.arange(2)) for _ in range(5)]).reshape(-1,128)).cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,idx in enumerate(order):
        for g,lr in zip(opt.param_groups,(.002,.00008)):
            g["lr"] = lr*min(1,(i+1)/100)*(1-.9*i/len(order))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            s = net(x[idx])
            loss = F.cross_entropy(s.flatten(0,1),y[idx].flatten())
            probs = s.float().softmax(-1)
            loss += .3*(probs[::2]-probs[1::2]).square().sum(-1).mean()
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
