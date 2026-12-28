"""Matched fresh Ettin encoders, no inherited Ray weights."""
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
from experiments.ray_v96 import Abstract, contrast, SEEDS, candidates, train_loss, evaluate

OUT = Path("runs/ray97-model")
CKPT = Path("checkpoints/ray-v9.7")
PATHS = {"17m":".ettin","68m":"runs/ettin68"}
ARMS = ("17m_base","17m_qwen","68m_base","68m_qwen")


class Scaled(Abstract):
    def __init__(self,mode,seed=17):
        nn.Module.__init__(self)
        path = PATHS[mode.split("_")[0]]
        self.mode = mode
        self.tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.base = AutoModel.from_pretrained(path,attn_implementation="sdpa",reference_compile=False,
                                              local_files_only=True)
        self.base.requires_grad_(False)
        self.base.layers[-4:].requires_grad_(True)
        self.base.final_norm.requires_grad_(True)
        h = self.base.config.hidden_size
        torch.manual_seed(seed)
        self.heads = nn.ModuleDict(dict(
            slots=nn.Linear(128,11),out=nn.Linear(128,11),queries=nn.Linear(128,4),bit=nn.Linear(128,1),
            bind=nn.Linear(128,4),inject=nn.Linear(4,128,bias=False),
            project=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,128),nn.GELU())))
        nn.init.zeros_(self.heads.inject.weight)

    def restore(self,seed=17):
        state = load_file(CKPT/f"{self.mode}-{seed}.safetensors")
        if state.keys()!=self.trainable().keys():
            raise ValueError("Unexpected weights")
        self.load_state_dict(state,strict=False)
        return self.eval()


def targets(rows,records):
    bank = {r["id"]:r["prob"] for r in records if r["keep"]}
    values = [bank.get(sha256(q.encode()).hexdigest()) if i>=64000 or i%40>=4 else None
              for i,(q,p) in enumerate(rows)]
    return torch.tensor([v if v is not None else [0.]*4 for v in values]),torch.tensor([v is not None for v in values])


def teacher_loss(b,soft,keep):
    loss = F.binary_cross_entropy_with_logits(b,soft,reduction="none").mean(1)
    return (loss*keep).sum()/keep.sum().clamp_min(1)


def run(mode,seed,rows,records):
    net = Scaled(mode,seed).cuda().train()
    soft,keep = [t.cuda() for t in targets(rows,records)]
    x = net.tok([q for q,_ in rows],padding=True,return_tensors="pt").input_ids.cuda()
    y = torch.tensor([p for _,p in rows],device="cuda")
    mask = torch.tensor([evaluate(p) for _,p in rows],device="cuda")
    index = torch.arange(len(rows),device="cuda")
    new = (index%8>=4)&(index<64000)
    bits = ((mask[:,None]>>torch.arange(4,device="cuda"))&1).float()
    mentions = (y[:,:,None]==torch.arange(1,5,device="cuda")).any(1).float()
    bank = candidates("cuda")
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
        for g,lr in zip(opt.param_groups,(.002,.00008)):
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
            if mode.endswith("_qwen"):
                loss = loss+.25*teacher_loss(b,soft[idx],keep[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert torch.isfinite(loss)
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/f"{mode}-{seed}.safetensors")
    return dict(seconds=elapsed,teacher_rows=int(keep.sum()) if mode.endswith("_qwen") else 0,
                steps=len(order),peak=torch.cuda.max_memory_allocated(),total=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in net.trainable().values()))


def main():
    import gc
    from experiments.ray97_teacher import teach
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(5)
    blob = Path("rows.json").read_bytes()
    rows = json.loads(blob)
    teach(rows,OUT)
    gc.collect()
    torch.cuda.empty_cache()
    cache = (OUT/"teacher.json").read_bytes()
    records = json.loads(cache)["records"]
    report = dict(gpu=torch.cuda.get_device_name(),sha256=sha256(blob).hexdigest(),
                  teacher_sha256=sha256(cache).hexdigest(),seeds={})
    for i,seed in enumerate(SEEDS):
        report["seeds"][seed] = {}
        order = ARMS if i%2==0 else ARMS[::-1]
        for arm in order:
            stats = run(arm,seed,rows,records)
            report["seeds"][seed][arm] = stats
            print(seed,arm,stats,flush=True)
    (OUT/"training.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
