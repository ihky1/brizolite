"""Learn candidate verification and prior-state reliability from frozen v0.9 outputs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from experiments.prism08_data import ORD, COLORS, inventory
from experiments.prism09_demo import legal, load
from experiments.prism10_data import training
from experiments.vprism08 import prepare

CKPT = Path("checkpoints/prism-v0.10")
OUT = Path("runs/vprism10")


class Verify(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x):
        return self.net(x)


@torch.no_grad()
def logits(model,rows):
    device = next(model.parameters()).device
    op,ptr = model(*(x.to(device) for x in prepare(model.tokenizer,rows)))
    a,b = ptr.log_softmax(-1).unbind(1)
    return list(zip(op.log_softmax(-1).tolist(),a.tolist(),b.tolist()))


def options(state,text,scores):
    op,a,b = scores
    words = re.findall(r"[a-z0-9]+",text.lower())
    positions = [ORD.index(w) for w in words if w in ORD]
    colors = {k for k,v in COLORS.items() if v in words}
    numbers = [n for n,w in enumerate(("","one","two","three","four")) if n and (str(n) in words or w in words)]
    mix = any(w in words for w in ("mix","stir","blend"))
    move = any(w in words for w in ("move","transfer","pour"))
    rows = []
    for act,nxt in legal(state):
        k,i,j = act
        amount = {6:1,7:2,11:3,12:4}.get(k,0)
        dest = b[j] if k<2 else 0
        score = op[k]+a[i]+dest
        rows.append((score,act,nxt,[
            max(-20,score)/5,max(-20,op[k])/5,max(-20,a[i])/5,max(-20,dest)/5,
            k<2,k==13,amount/4,len(state[i])/4,len(state[j])/4,
            bool(positions),bool(positions and positions[0]==i),
            len(positions)>1,len(positions)>1 and positions[-1]==j,
            bool(colors),bool(colors.intersection(state[i])),bool(colors.intersection(state[j])),
            bool(numbers),amount in numbers,mix,move,"all" in words,
            max(op),max(a)]))
    rows.sort(key=lambda r:-r[0])
    for row in rows:
        row[3].append(max(-20,rows[0][0])/5)
    return rows


def corpus(model):
    rng = Random(17)
    seen = set()
    contexts = set()
    counts = Counter()
    vectors = []
    prompts = list(training())
    rng.shuffle(prompts)
    digest = sha256()
    for start in range(0,len(prompts),128):
        part = prompts[start:start+128]
        rows = [dict(objects=inventory(s),past=p,text=t) for _,s,p,t,_,_ in part]
        for (src,s,p,t,target,clean),scores in zip(part,logits(model,rows),strict=True):
            candidates = options(s,t,scores)
            # Retain high-scoring errors, the true action if reachable, and random distractors.
            tail = candidates[5:]
            rng.shuffle(tail)
            selected = candidates[:5]+sorted(tail,key=lambda x:x[2]!=target)[:5]
            key = repr((s,p,t)).encode()
            for _,act,nxt,features in selected:
                fingerprint = sha256(key+bytes(act)).digest()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                contexts.add(key)
                labels = [nxt==target,clean]
                digest.update(fingerprint+bytes(labels))
                counts[src] += 1
                counts["correct"] += labels[0]
                counts["altered"] += not clean
                vectors.append(features+labels)
                if len(vectors)==500000:
                    return torch.tensor(vectors,dtype=torch.float32,device="cuda"),dict(
                        examples=len(vectors),counts=dict(counts),digest=digest.hexdigest(),
                        contexts=len(contexts))
        if start%12800==0:
            print("verification records",len(vectors))
    raise RuntimeError(f"Only {len(vectors)} unique candidates")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = load("expanded").model.cuda().eval().requires_grad_(False)
    head = Verify().cuda()
    start = perf_counter()
    ds,report = corpus(model)
    torch.cuda.synchronize()
    report.update(preparation=perf_counter()-start,gpu=torch.cuda.get_device_name(),
                  trainable=sum(p.numel() for p in head.parameters()),
                  parameters=sum(p.numel() for p in list(head.parameters())+list(model.parameters())))
    opt = torch.optim.AdamW(head.parameters(),lr=.003)
    start = perf_counter()
    for epoch in range(6):
        for idx in torch.randperm(len(ds),device="cuda").split(1024):
            batch = ds[idx]
            loss = F.binary_cross_entropy_with_logits(head(batch[:,:24]),batch[:,24:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(epoch,loss.item())
    torch.cuda.synchronize()
    report.update(seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())
    save_file(head.state_dict(),OUT/"verify.safetensors")
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
