"""Language grounding on observed states. The target state is never serialized as input."""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from brizolite.nano import Nano, REV
from experiments.prism07_model import Binder
from experiments.prism08_data import ROOT, ABSTAIN, LOCATE, COMMON

BASE = Path("checkpoints/prism-v0.7/ettin.safetensors")
OUT = Path("runs/vprism08")
CKPT = Path("checkpoints/prism-v0.8")


def request(row,history=True):
    context = row["past"] if history else ""
    text = ("Previous: "+context+" | " if context else "")+"Now: "
    begin = len(text)
    text += row["text"]
    end = len(text)
    spans = []
    for obj in row["objects"]:
        text += " | "
        start = len(text)
        text += obj
        spans.append((start,len(text)))
    return text,[(begin,end)]+spans


def prepare(tokenizer,rows,history=True):
    prompts = [request(r,history) for r in rows]
    batch = tokenizer([t for t,_ in prompts],return_offsets_mapping=True,padding=True,return_tensors="pt")
    spans = batch.pop("offset_mapping")
    # Group 0 is history/separators, 1 current instruction, 2..N+1 candidate descriptions.
    groups = torch.zeros_like(batch.input_ids)
    for i,(_,regions) in enumerate(prompts):
        offsets = spans[i].tolist()
        k = 0
        for j,(a,b) in enumerate(offsets):
            if a==b:
                continue
            while k<len(regions) and a>=regions[k][1]:
                k+=1
            if k<len(regions) and b>regions[k][0]:
                groups[i,j]=k+1
        if not (groups[i]==1).any() or groups[i].max()!=len(regions):
            raise ValueError("Missing query or object")
    if batch.input_ids.size(1)>256:
        raise ValueError("Input exceeds 256 tokens")
    return batch.input_ids,batch.attention_mask,groups


class Ground(nn.Module):
    def __init__(self,tune,path=".ettin"):
        super().__init__()
        base = Nano(path)
        self.tokenizer = base.tokenizer
        self.encoder = base.encoder
        if tune:
            self.encoder.layers[-2:].requires_grad_(True)
            self.encoder.final_norm.requires_grad_(True)
        old = Binder("ettin",0)
        old.load_state_dict(load_file(BASE))
        self.tokens = old.tokens
        self.op = nn.Linear(256,16)
        with torch.no_grad():
            self.op.weight[:11].copy_(old.op.weight)
            self.op.bias[:11].copy_(old.op.bias)
        self.pointer = old.pointer
        self.match = nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,2))

    def forward(self,ids,mask,groups):
        h = self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        h = self.tokens(h)
        weights = (groups[:,None,:]==torch.arange(1,18,device=ids.device)[None,:,None]).float()
        sizes = weights.sum(-1,keepdim=True)
        pooled = weights.bmm(h)/sizes.clamp_min(1)
        query = pooled[:,0]
        peak = h.masked_fill((groups!=1).unsqueeze(-1),-1e4).amax(1)
        op = self.op(torch.cat([query,peak],1))
        obj = pooled[:,1:]
        joint = torch.cat([obj,query[:,None].expand_as(obj),obj*query[:,None]],-1)
        ptr = self.pointer(obj)+self.match(joint)
        return op,ptr.masked_fill(sizes[:,1:]==0,-1e4).transpose(1,2)


def data(model,rows,history=True):
    parts = []
    for i in range(0,len(rows),512):
        parts.append(prepare(model.tokenizer,rows[i:i+512],history))
    width = max(v[0].size(1) for v in parts)
    return tuple(torch.cat([F.pad(v,(0,width-v.size(1))) for v in column]).cuda()
                 for column in zip(*parts))+(torch.tensor([r["label"] for r in rows],device="cuda"),)


def decode(op,ptr):
    k = op.argmax(1)
    a,b = ptr.argmax(2).unbind(1)
    move = k<4
    b = torch.where(move,b,a)
    conf = op.softmax(-1).amax(1)*ptr[:,0].softmax(-1).amax(1)
    conf = conf*torch.where(move,ptr[:,1].softmax(-1).amax(1),1.)
    bad = (k==ABSTAIN)|(move&(a==b))
    return torch.stack([k,a,b],1),conf,bad


@torch.no_grad()
def predictions(model,ds):
    model.eval()
    op,ptr = (torch.cat(x) for x in zip(*(model(*[v[i:i+128] for v in ds[:3]])
                                         for i in range(0,len(ds[0]),128))))
    pred,confidence,bad = decode(op,ptr)
    return [dict(pred=p,confidence=c,bad=b) for p,c,b in zip(pred.tolist(),confidence.tolist(),bad.tolist())]


def choose(dev,preds):
    # Maximize coverage at >=85% joint accuracy, with a 10% minimum coverage.
    options = []
    for i in range(101):
        accepted = [(r,p) for r,p in zip(dev,preds) if not p["bad"] and p["confidence"]>=i/100]
        if len(accepted)>=len(dev)*.1:
            acc = sum(r["label"]==p["pred"] for r,p in accepted)/len(accepted)
            options.append((acc>=.85,len(accepted) if acc>=.85 else acc,-i))
    return -max(options)[2]/100 if options else 1.


def metrics(rows,preds,threshold):
    result = {}
    groups = dict(human=lambda r:r["kind"]=="alchemy",
                  compatible=lambda r:r["kind"]=="alchemy" and r["label"][0] in COMMON,
                  pronoun=lambda r:r.get("pronoun",False),rea=lambda r:r["kind"]=="rea",
                  ambiguous=lambda r:r["label"][0]==ABSTAIN,
                  resolved=lambda r:r["kind"]=="context" and r["label"][0]!=ABSTAIN,
                  unique=lambda r:r["kind"]=="unique")
    for group,select in groups.items():
        subset = [(r,p) for r,p in zip(rows,preds,strict=True) if select(r)]
        ok = lambda r,p: not p["bad"] and p["pred"]==r["label"]
        accepted = [(r,p) for r,p in subset if not p["bad"] and p["confidence"]>=threshold]
        n = len(subset)
        result[group]=dict(count=n,exact=sum(ok(r,p) for r,p in subset)/n,
                           binding=sum(not p["bad"] and p["pred"][1:]==r["label"][1:] for r,p in subset)/n,
                           raw_refusal=sum(p["bad"] for _,p in subset)/n,coverage=len(accepted)/n,
                           accepted_accuracy=sum(ok(r,p) for r,p in accepted)/len(accepted) if accepted else None)
    pairs = [p["pred"]==r["label"] and not p["bad"] for r,p in zip(rows,preds) if groups["resolved"](r)]
    result["both_contexts"] = sum(x and y for x,y in zip(pairs[::2],pairs[1::2]))/(len(pairs)//2)
    return result


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    blob = (ROOT/"ground.json").read_bytes()
    rows = json.loads(blob)
    report = dict(gpu=torch.cuda.get_device_name(),revision=REV,digest=sha256(blob).hexdigest())
    torch.manual_seed(17)
    ref = Ground(False)
    train,dev,test = [data(ref,rows[k]) for k in ("train","dev","test")]
    empty = data(ref,rows["test"],False)
    print("prepared",train[0].shape)
    for tune in (False,True):
        name = "tuned" if tune else "frozen"
        torch.manual_seed(17)
        model = Ground(tune).cuda()
        params = dict(model.named_parameters())
        groups = [dict(params=[p for k,p in params.items() if not k.startswith("encoder.")],lr=.001)]
        if tune:
            groups.append(dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=4e-5))
        opt = torch.optim.AdamW(groups,fused=True)
        batches = (len(rows["train"])+63)//64
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,batches*4,eta_min=5e-6)
        start = perf_counter()
        gen = torch.Generator(device="cuda").manual_seed(17)
        for epoch in range(4):
            for idx in torch.randperm(len(train[0]),generator=gen,device="cuda").split(64):
                x,m,g,y = (v[idx] for v in train)
                op,ptr = model(x,m,g)
                loss = F.cross_entropy(op,y[:,0])+F.cross_entropy(ptr.transpose(1,2),y[:,1:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
            print(name,epoch,loss.item())
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        threshold = choose(rows["dev"],predictions(model,dev))
        preds = predictions(model,test)
        summary = metrics(rows["test"],preds,threshold)
        summary.update(seconds=elapsed,threshold=threshold,parameters=sum(p.numel() for p in params.values()),
                       trainable=sum(p.numel() for p in params.values() if p.requires_grad),
                       no_history=metrics(rows["test"],predictions(model,empty),threshold))
        report[name]=summary
        print(name,summary["human"],summary["rea"])
        save_file({k:p.detach() for k,p in params.items() if p.requires_grad},OUT/f"{name}.safetensors")
        (OUT/f"{name}.json").write_text(json.dumps(preds))
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
