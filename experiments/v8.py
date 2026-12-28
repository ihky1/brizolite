"""Ray v8. Four task scores from a single Ettin query/document pass."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from experiments.ray8_data import ROOT, TASKS, WIDTH, encode

OUT = Path("runs/v8")
CKPT = Path("checkpoints/ray-v8")
SEEDS = (17,29,43)


class Ray(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(".ettin")
        self.base = AutoModel.from_pretrained(".ettin",attn_implementation="sdpa",reference_compile=False)
        self.base.requires_grad_(False)
        self.base.layers[-2:].requires_grad_(True)
        self.base.final_norm.requires_grad_(True)
        self.heads = nn.ModuleDict({t: nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64),
                                  nn.GELU(),nn.Linear(64,1)) for t in TASKS})

    def trainable(self):
        return {k:p for k,p in self.named_parameters() if p.requires_grad}

    def forward(self,ids):
        mask = ids.ne(self.tok.pad_token_id)
        h = self.base(input_ids=ids,attention_mask=mask).last_hidden_state
        avg = (h * mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        features = torch.cat((h[:,0],avg),1)
        return torch.cat([head(features) for head in self.heads.values()],1)

    @torch.inference_mode()
    def score(self,docs,questions,task="classification"):
        if not docs or len(docs)!=len(questions):
            raise ValueError("Supply equal nonempty batches")
        x = torch.from_numpy(encode(self.tok,docs,questions)).long().to(next(self.parameters()).device)
        return self(x)[:,TASKS.index(task)].float().sigmoid().tolist()

    def restore(self,seed=17):
        weights = load_file(CKPT/f"ray-{seed}.safetensors")
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected Ray v8 checkpoint")
        self.load_state_dict(weights,strict=False)
        return self.eval()


@torch.no_grad()
def distill():
    teacher = AutoModelForSequenceClassification.from_pretrained("teacher").cuda().eval()
    tok = AutoTokenizer.from_pretrained("teacher")
    assert teacher.config.id2label[1].lower()=="entailment"
    pairs = [json.loads(s) for s in (ROOT/"teacher.jsonl").read_text().splitlines()]
    assert len(pairs)==50000
    probs = []
    for i in range(0,len(pairs),256):
        a,b = zip(*pairs[i:i+256])
        x = tok(list(a),list(b),padding=True,truncation=True,max_length=112,return_tensors="pt").to("cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            raw = teacher(**x).logits
        probs.append(raw.float().softmax(-1)[:,1])
    return torch.cat(probs)


def batches(lengths,seed,batch=384):
    # Shuffle inside length buckets, then mix their batches.
    rng = np.random.default_rng(seed)
    order = []
    low = 0
    for cap in (32,48,64,80,96,112):
        ids = np.flatnonzero((lengths>low)&(lengths<=cap))
        rng.shuffle(ids)
        order.extend((cap,ids[i:i+batch]) for i in range(0,len(ids),batch))
        low = cap
    rng.shuffle(order)
    return order


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    raw = np.load(ROOT/"train.npy",mmap_mode="r")
    manifest = json.loads((ROOT/"manifest.json").read_text())
    assert raw.shape==(3000000,WIDTH+2) and sha256(raw).hexdigest()==manifest["sha256"]
    report = dict(gpu=torch.cuda.get_device_name(),data=manifest,seeds={})
    start = perf_counter()
    soft = distill()
    assert torch.isfinite(soft).all()
    report.update(kd_count=len(soft),teacher_seconds=perf_counter()-start)
    print("teacher",report["teacher_seconds"])
    ds = torch.tensor(raw.astype(np.int32),device="cuda")
    labels = ds[:,-1].float()
    labels[:len(soft)] = .5*labels[:len(soft)]+.5*soft
    heads = ds[:,WIDTH].long()
    lengths = ds[:,:WIDTH].ne(50283).sum(1).cpu().numpy()
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Ray().cuda().train()
        opt = torch.optim.AdamW([dict(params=model.heads.parameters(),lr=.001),
                                 dict(params=[p for p in model.base.parameters() if p.requires_grad],lr=6e-5)],
                                fused=True)
        order = batches(lengths,seed)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt,[.001,6e-5],total_steps=len(order),
                                                       pct_start=.06,cycle_momentum=False)
        report.update(parameters=sum(p.numel() for p in model.parameters()),
                      trainable=sum(p.numel() for p in model.trainable().values()))
        start = perf_counter()
        total = 0
        for step,(cap,idx) in enumerate(order):
            ids = torch.as_tensor(idx,device="cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits = model(ds[ids,:cap])
                scores = logits.gather(1,heads[ids,None]).flatten()
                loss = F.binary_cross_entropy_with_logits(scores,labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            schedule.step()
            total += len(idx)
            if step%1000==0:
                print(seed,total,loss.item(),round(perf_counter()-start,1))
        assert total==len(ds) and torch.isfinite(loss)
        torch.cuda.synchronize()
        report["seeds"][seed] = dict(seconds=perf_counter()-start,examples=total,steps=len(order))
        print(report["seeds"][seed])
        save_file({k:p.detach() for k,p in model.trainable().items()},OUT/f"ray-{seed}.safetensors")
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
