"""Train a small feature map on balanced episodes. Freeze the entire v6.6 model."""
import json
import os
from itertools import permutations
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from brizolite.episodes import GRID,TRAIN,rule,evaluation
from brizolite.v7 import NanoV3,RuleHead,features,prompt

OUT = Path("runs/v7")
BASE = Path("checkpoints/nano-v6.6/full")
SEEDS = (17,29,43)


def pools():
    groups = []
    for name in TRAIN:
        for order in permutations(range(3)):
            truth = [rule(name,[x[i] for i in order]) for x in GRID]
            groups.append([[i for i,t in enumerate(truth) if t==y] for y in (False,True)])
    # Sample without replacement within each class, ignoring padded positions.
    mask = torch.zeros(len(groups),2,len(GRID),dtype=torch.bool)
    for i,pair in enumerate(groups):
        for y,indices in enumerate(pair):
            mask[i,y,indices] = True
    return mask


def sample(mask,n,k):
    pool = mask[torch.randint(len(mask),(n,),device=mask.device)]
    draws = torch.rand(pool.shape,device=pool.device).masked_fill(~pool,-1).topk(k+1).indices
    y = torch.randint(2,(n,),device=pool.device)
    query = draws[torch.arange(n,device=pool.device),y,-1:]
    ids = torch.cat((draws[:,:,:k].reshape(n,-1),query),1)
    sign = torch.randint(2,(n,1),device=pool.device)*2-1
    labels = sign*torch.tensor([-1.,1.],device=pool.device).repeat_interleave(k)
    return ids,labels,((2*y-1)*sign[:,0]>0).float()


@torch.no_grad()
def baseline(model,episodes,grid=GRID):
    # v6.6 receives precisely the same labeled demonstrations, as a single string.
    rows = []
    for _,ids,labels in episodes:
        state,q = prompt([grid[i] for i in ids[:-1]],labels[:-1],grid[ids[-1]])
        rows.append(dict(state=state,questions={"demo":dict(type="noul",instructions=q,
                    criteria={"true":"Yes","false":"No"},open_set=False)}))
    preds = []
    for i in range(0,len(rows),32):
        block = rows[i:i+32]
        texts = [s for r in block for s in model.paths(r["state"],r["questions"])]
        from brizolite.v2 import joint_features
        scores = model.reader(None,None,joint_features(model.encode(texts))[None])[0].reshape(-1,2)
        preds.extend((scores[:,0]>scores[:,1]).int().tolist())
    return preds


@torch.no_grad()
def evaluate(head,bank,episodes):
    ids = torch.tensor([e[1] for e in episodes],device=bank.device)
    y = torch.tensor([e[2][:-1] for e in episodes],device=bank.device).float()*2-1
    result = {}
    for shots in (2,4,8):
        x = bank[torch.cat([ids[:,:shots],ids[:,-1:]],1)]
        labels = y[:,:shots]
        result[str(shots)] = (head(x,labels)>0).int().tolist()
    # Deterministic independent balanced shuffles, paired across label reversal.
    gen = torch.Generator().manual_seed(7)
    perm = torch.rand(len(y)//2,8,generator=gen).argsort(1).repeat_interleave(2,0).to(y.device)
    result["shuffled"] = (head(x,y.gather(1,perm))>0).int().tolist()
    return result


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    mask = pools().cuda()
    episodes = list(evaluation())+list(evaluation(True))
    report = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,runs={})
    for seed in SEEDS:
        model = NanoV3("joint",".ettin").restore(BASE/f"joint-{seed}.safetensors").cuda().requires_grad_(False)
        bank = features(model,GRID)
        torch.manual_seed(seed)
        head = RuleHead().cuda()
        stats = dict(initial=evaluate(head,bank,episodes),head=sum(p.numel() for p in head.parameters()),
                     base=sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(head.parameters(),lr=.002)
        start = perf_counter()
        for step in range(1600):
            ids,y,target = sample(mask,128,(1,2,4,4)[step%4])
            logits = head(bank[ids],y)
            loss = F.binary_cross_entropy_with_logits(logits,target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        stats["seconds"] = perf_counter()-start
        print(seed,stats["seconds"],flush=True)
        save_file({k:v.cpu() for k,v in head.state_dict().items()},OUT/f"rule-{seed}.safetensors")
        stats["trained"] = evaluate(head,bank,episodes)
        stats["v66"] = baseline(model,episodes)
        report["runs"][seed] = stats
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
