"""One exhaustive JEPA-style pretraining pass, followed by matched Ray adaptation."""
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from brizolite.nano import Nano
from brizolite.v3 import NanoV3
from experiments.jepa.order_model import embed
from experiments.prism03_data import WORLDS, STATES, ACTIONS, tables, state_text, command, adaptation
from experiments.prism_data import evaluation
from experiments.vprism import batches, evaluate, forward, tokenize

OUT = Path("runs/vprism03")
BASE = Path("checkpoints/ray-prism/ray-17.safetensors")
PRISM = OUT/"prism03-17.safetensors"
BATCH = 512
TOTAL = 8*4096*64
KINDS = ("stock","control","novel")


def predictor():
    return nn.Sequential(nn.LayerNorm(512), nn.Linear(512,256), nn.GELU(),
                         nn.Linear(256,4*32), nn.Unflatten(-1,(4,32)), nn.Linear(32,256))


def corpus(model, device):
    # Cache tokens separately. Form the full Cartesian product without repeated tokenization.
    tokenizer = model.tokenizer
    left, right = [], []
    for w, (_, _, k) in enumerate(WORLDS[:8]):
        left += tokenizer([state_text(w,s) for s in STATES], add_special_tokens=False).input_ids
        right += tokenizer([" "+command(w,a) for a in ACTIONS[k]], add_special_tokens=False).input_ids
    left = [[tokenizer.cls_token_id]+ids for ids in left]
    right = [ids+[tokenizer.sep_token_id] for ids in right]
    width = max(map(len,left)) + max(map(len,right))
    def padded(rows):
        return torch.tensor([r+[tokenizer.pad_token_id]*(width-len(r)) for r in rows],device=device)
    prefix, suffix = padded(left), padded(right)
    size = torch.tensor(list(map(len,left)),device=device)
    targets = torch.tensor([tables(k) for k in KINDS[:2]],device=device)
    pos = torch.arange(width,device=device)[None]
    def gather(idx):
        w, s, a = idx//(4096*64), (idx//64)%4096, idx%64
        offset = pos - size[idx//64,None]
        ids = torch.where(offset < 0, prefix[idx//64], suffix[(w*64+a)[:,None],offset.clamp_min(0)])
        return ids, (ids != tokenizer.pad_token_id).long(), targets[w//4,s,a]
    return gather


def predict_latent(model, head, ids, mask):
    h = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1,keepdim=True)
    return head(torch.cat((h[:,0], pooled),1))


def pretrain(model):
    torch.manual_seed(17)
    gather = corpus(model, "cuda")
    teacher = Nano(".ettin").cuda().eval()
    vectors = embed(teacher, [f"Value: {i}." for i in range(8)])
    bank = F.normalize(vectors-vectors.mean(0))
    head = predictor().cuda()
    opt = torch.optim.AdamW([dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=2e-5),
                             dict(params=head.parameters(),lr=.001)], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,TOTAL//BATCH)
    order = torch.randperm(TOTAL,device="cuda")
    losses = []
    torch.cuda.synchronize()
    start = perf_counter()
    for step, idx in enumerate(order.split(BATCH),1):
        ids, mask, target = gather(idx)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            pred = predict_latent(model,head,ids,mask)
        loss = (pred.float()-bank[target]).square().sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.detach())
        if step == 1 or step%512 == 0:
            print("pretrain",step*BATCH,torch.stack(losses[-100:]).mean().item(),perf_counter()-start)
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    save_file(model.tuning_state(),PRISM)
    save_file({**head.state_dict(),"bank":bank},OUT/"predictor.safetensors")
    return dict(seconds=seconds,count=TOTAL,first100=torch.stack(losses[:100]).mean().item(),
                last100=torch.stack(losses[-100:]).mean().item())


def adapt(model, data, seed, n):
    ids, mask, y = data
    opt = torch.optim.AdamW([dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=3e-5),
                             dict(params=model.reader.parameters(),lr=.0002)],fused=True)
    gen = torch.Generator().manual_seed(seed)
    draws = torch.stack([torch.randperm(n,generator=gen)[:32] for _ in range(96)]).cuda()
    for idx in draws:
        scores, _ = forward(model,ids.view(-1,2,ids.size(1))[idx].flatten(0,1),
                            mask.view(-1,2,mask.size(1))[idx].flatten(0,1))
        loss = F.cross_entropy(scores,y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = NanoV3("joint",".ettin").restore(BASE).cuda()
    report = dict(gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),
                  pretrain=pretrain(model),runs=[])
    prior = {k:batches(model,v,64) for k,v in evaluation() if k in ("known","rules","retention")}
    for kind in KINDS:
        tests = {name:batches(model,adaptation(kind,0,True,alt),64)
                 for name,alt in (("normal",False),("alternate",True))}
        for seed in (17,29,43):
            data = [v.cuda() for v in tokenize(model,adaptation(kind,seed))]
            for n in ((0,32,128,512) if seed==17 else (32,128,512)):
                for arm,path in (("ray",BASE),("prism",PRISM)):
                    model.restore(path)
                    if n:
                        adapt(model,data,seed,n)
                    if kind=="stock" and n==0:
                        report[arm] = evaluate(model,prior)
                    scores = evaluate(model,tests)
                    report["runs"].append(dict(kind=kind,seed=seed,n=n,arm=arm,**scores))
            print("adapted",kind,seed)
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
