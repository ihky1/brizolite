"""Prism v0.6. Shared object transition with intermediate and counterfactual supervision."""
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from brizolite.nano import Nano
from brizolite.v3 import NanoV3
from experiments.jepa.order_model import embed
from experiments.prism_data import evaluation
from experiments.prism06_data import SHAPES, paired_rows, parse
from experiments.vprism import batches, evaluate, forward
from experiments.vprism03 import BASE, TOTAL, BATCH
from experiments.vprism04 import ARMS, INTERVAL, replay_cache, replay_loss

ROOT = Path("checkpoints/prism-v0.6")
OUT = Path("runs/vprism06")
STEPS = TOTAL//BATCH
PASSES = 4


def encode_commands(model):
    tokens = model.tokenizer(list(SHAPES),padding=True,return_tensors="pt").to(next(model.parameters()).device)
    h = model.encoder(input_ids=tokens.input_ids,attention_mask=tokens.attention_mask).last_hidden_state
    mask = tokens.attention_mask.unsqueeze(-1)
    return (h*mask).sum(1)/mask.sum(1)


class World(nn.Module):
    """One shared network per object. Inputs have no identifier or absolute slot index."""
    def __init__(self, arm, bank):
        super().__init__()
        self.arm = arm
        self.register_buffer("bank",bank)
        self.command = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,32),nn.LayerNorm(32))
        self.update = nn.Sequential(nn.Linear(32+3*8+2,192),nn.GELU(),
                                    nn.Linear(192,192),nn.GELU(),
                                    nn.Linear(192,8 if arm=="ce" else 256))

    def forward(self, encoded, initial, actions, hard=False):
        commands = self.command(encoded)
        slots = torch.arange(4,device=initial.device)[None]
        rows = torch.arange(len(initial),device=initial.device)
        state = (initial[...,None]==torch.arange(8,device=initial.device)).float()
        preds = []
        for action in actions.unbind(1):
            cmd,a,b = action.unbind(1)
            roles = torch.stack((slots==a[:,None],slots==b[:,None]),-1).float()
            context = torch.cat((commands[cmd],state[rows,a],state[rows,b]),-1)
            features = torch.cat((state,roles,context[:,None].expand(-1,4,-1)),-1)
            raw = self.update(features)
            logits = raw if self.arm=="ce" else 10*(raw @ self.bank.T)
            state = logits.softmax(-1)
            if hard:
                state = (logits.argmax(-1,keepdim=True)==torch.arange(8,device=initial.device)).float()
            preds.append((raw,state))
        return tuple(torch.stack(part,1) for part in zip(*preds))


def objective(arm, raw, probs, targets, bank):
    # Every step is supervised. Gradients flow through predicted distributions.
    truth = (targets[...,None]==torch.arange(8,device=targets.device)).float()
    if arm=="ce":
        primary = F.cross_entropy(raw.flatten(0,-2),targets.flatten())
    else:
        primary = (raw-bank[targets]).square().sum(-1).mean()
    # Both trajectories share an initial state, and only the first command differs.
    error = probs-truth
    delta = (error[::2]-error[1::2]).square().sum(-1).mean()
    return primary + .25*delta


def dataset():
    count = TOTAL//(4*PASSES*2)
    result = []
    for n in range(1,5):
        data = zip(*paired_rows(n,count,17))
        result.append(tuple(torch.tensor(x,device="cuda") for x in data))
    return result


def fit(model,arm,bank,data,replay):
    model.restore(BASE)
    torch.manual_seed(17)
    head = World(arm,bank).cuda()
    opt = torch.optim.AdamW([dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=2e-5),
                             dict(params=head.parameters(),lr=.002)],fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    gen = torch.Generator(device="cuda").manual_seed(606)
    losses = []
    start = perf_counter()
    for epoch in range(PASSES):
        size = len(data[0][0])//2
        perms = torch.stack([torch.randperm(size,generator=gen,device="cuda") for _ in data])
        indices = (2*perms[...,None]+torch.arange(2,device="cuda")).flatten(1)
        for i in range(STEPS//PASSES):
            # Rotate horizons so replay is not always attached to the longest one.
            h = (i+i//4)%4
            idx = indices[h,(i//4)*BATCH:(i//4+1)*BATCH]
            s,a,t = (x[idx] for x in data[h])
            raw,probs = head(encode_commands(model),s,a)
            loss = objective(arm,raw,probs,t,bank)
            opt.zero_grad(set_to_none=True)
            model.reader.zero_grad(set_to_none=True)
            step = epoch*(STEPS//PASSES)+i
            if (step+1)%INTERVAL==0:
                x,m,y,teacher = replay[step//INTERVAL]
                logits,_ = forward(model,x,m)
                loss = loss+replay_loss(logits,y,teacher)
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        print(arm,epoch+1,torch.stack(losses[-100:]).mean().item(),perf_counter()-start)
    torch.cuda.synchronize()
    stats = dict(seconds=perf_counter()-start,head=sum(p.numel() for p in head.parameters()),
                 first100=torch.stack(losses[:100]).mean().item(),last100=torch.stack(losses[-100:]).mean().item())
    save_file(model.tuning_state(),OUT/f"{arm}-17.safetensors")
    save_file(head.state_dict(),OUT/f"{arm}-head.safetensors")
    return stats


def load(arm,root=ROOT):
    model = NanoV3("joint",".ettin").restore(root/f"{arm}-17.safetensors")
    weights = load_file(root/f"{arm}-head.safetensors")
    head = World(arm,weights["bank"]).eval()
    head.load_state_dict(weights)
    with torch.no_grad():
        return head,encode_commands(model)


@torch.no_grad()
def predict(bundle,texts,hard=True):
    head,encoded = bundle
    _,states,actions = zip(*(parse(text) for text in texts))
    _,probs = head(encoded,torch.tensor(states),torch.tensor(actions),hard)
    return probs.argmax(-1)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = NanoV3("joint",".ettin").restore(BASE).cuda()
    vectors = embed(Nano(".ettin").cuda().eval(), [f"Value: {i}." for i in range(8)])
    bank = F.normalize(vectors-vectors.mean(0))
    data = dataset()
    replay = replay_cache(model)
    prior = {k:batches(model,v,64) for k,v in evaluation()}
    report = dict(gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),
                  ray=evaluate(model,prior),passes=PASSES,steps=STEPS,batch=BATCH)
    for arm in ARMS:
        stats = fit(model,arm,bank,data,replay)
        stats["retention"] = evaluate(model,prior)
        report[arm] = stats
    (OUT/"training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
