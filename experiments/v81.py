"""Fresh Ettin initialization, listwise relevance and held-out temperature fitting."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments.ray8_data import WIDTH, TASKS, encode
from experiments.ray81_data import N, SIZES
from experiments.v8 import Ray, SEEDS

CKPT = Path("checkpoints/ray-v8.1")
OUT = Path("runs/v81")


class Generalist(Ray):
    def __init__(self):
        super().__init__()
        self.base.layers[-4:].requires_grad_(True)
        self.temperature = 1.

    def restore(self,seed=17):
        path = CKPT/f"ray-{seed}.safetensors"
        weights = load_file(path)
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected Ray v8.1 checkpoint")
        with safe_open(path,framework="pt") as f:
            self.temperature = float(f.metadata()["temperature"])
        if not .25<=self.temperature<=5:
            raise ValueError("Invalid temperature")
        self.load_state_dict(weights,strict=False)
        return self.eval()

    @torch.inference_mode()
    def score(self,docs,questions,task="classification"):
        if not docs or len(docs)!=len(questions):
            raise ValueError("Supply equal nonempty batches")
        x = torch.from_numpy(encode(self.tok,docs,questions)).long().to(next(self.parameters()).device)
        scores = self(x)[:,TASKS.index(task)].float()
        return (scores/(self.temperature if task=="classification" else 1.)).sigmoid().tolist()


def fit_temperature(scores,y):
    grid = torch.linspace(.25,5,476,device=scores.device)
    losses = F.binary_cross_entropy_with_logits(scores[None,:]/grid[:,None],
                 y[None,:].expand(len(grid),-1),reduction="none").mean(1)
    return float(grid[losses.argmin()])


def batches(lengths,begin,end,seed,size=768):
    # All four passages for a query stay together through shuffling and padding.
    rng = np.random.default_rng(seed)
    plan = []
    rank = np.arange(begin,end).reshape(-1,4)
    other = np.r_[0:begin,end:len(lengths)][:,None]
    for ids,is_rank in ((rank,True),(other,False)):
        widths = lengths[ids].max(1)
        low = 0
        for cap in (32,48,64,80,96,112):
            part = ids[(widths>low)&(widths<=cap)]
            rng.shuffle(part)
            flat = part.ravel()
            plan.extend((cap,is_rank,flat[j:j+size]) for j in range(0,len(flat),size))
            low = cap
    rng.shuffle(plan)
    return plan


def objective(logits,y,ranking):
    loss = F.binary_cross_entropy_with_logits(logits,y)
    if ranking:
        group = logits.reshape(-1,4)
        loss = .4*loss+.6*F.cross_entropy(group,y.reshape(-1,4).argmax(1))
    return loss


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
    assert len(out)==SIZES["snli"] and torch.isfinite(out).all()
    return out


@torch.no_grad()
def calibrate(model,rows):
    model.eval()
    ids = torch.from_numpy(encode(model.tok,[r["passage"] for r in rows],
                                  [r["question"]+"?" for r in rows])).long().cuda()
    scores = torch.cat([model(x)[:,0] for x in ids.split(128)])
    y = torch.tensor([r["label"] for r in rows],device="cuda",dtype=torch.float32)
    return fit_temperature(scores,y)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    report = dict(gpu=torch.cuda.get_device_name(),seeds={},data=json.loads(Path("manifest.json").read_text()))
    raw = np.memmap("train.bin",dtype="<u2",mode="r",shape=(N,WIDTH+2))
    assert sha256(raw).hexdigest()==report["data"]["sha256"]
    begin = SIZES["snli"]
    end = begin+SIZES["ranking"]
    assert np.all(raw[begin:end,WIDTH]==1)
    assert np.all(raw[begin:end,-1].reshape(-1,4)==[1,0,0,0])
    start = perf_counter()
    soft = teach("/teacher")
    report.update(kd_count=len(soft),teacher_seconds=perf_counter()-start)
    ds = torch.tensor(raw.astype(np.int32),device="cuda")
    y = ds[:,-1].float()
    y[:begin] = .6*y[:begin]+.4*soft
    heads = ds[:,WIDTH].long()
    lengths = ds[:,:WIDTH].ne(50283).sum(1).cpu().numpy()
    cal = json.loads(Path("cal.json").read_text())
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Generalist().train().cuda()
        params = list(model.trainable().values())
        report.update(parameters=sum(p.numel() for p in model.parameters()),
                      trainable=sum(p.numel() for p in params))
        opt = torch.optim.AdamW([dict(params=model.heads.parameters(),lr=.001),
                                 dict(params=[p for p in model.base.parameters() if p.requires_grad],lr=6e-5)],
                                fused=True)
        order = batches(lengths,begin,end,seed)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt,[.001,6e-5],total_steps=len(order),
                                                       pct_start=.06,cycle_momentum=False)
        total = 0
        start = perf_counter()
        for step,(cap,rank,idx) in enumerate(order):
            ids = torch.as_tensor(idx,device="cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits = model(ds[ids,:cap]).gather(1,heads[ids,None]).flatten()
                loss = objective(logits,y[ids],rank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            schedule.step()
            total += len(idx)
            if step%1000==0:
                print(seed,total,loss.item(),round(perf_counter()-start,1))
        assert total==N and torch.isfinite(loss)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        temperature = calibrate(model,cal)
        report["seeds"][seed] = dict(seconds=elapsed,examples=total,steps=len(order),temperature=temperature)
        print(report["seeds"][seed])
        save_file({k:p.detach() for k,p in model.trainable().items()},OUT/f"ray-{seed}.safetensors",
                  metadata=dict(temperature=str(temperature)))
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
