"""Matched predictive pretraining with replay and a frozen Ray teacher."""
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from brizolite.nano import Nano
from brizolite.v3 import NanoV3
from experiments.jepa.order_model import embed
from experiments.prism_data import training, evaluation
from experiments.prism03_data import adaptation
from experiments.vprism import batches, evaluate, forward, tokenize
from experiments.vprism03 import (BASE, BATCH, TOTAL, KINDS, adapt, corpus,
                                   predict_latent, predictor)

OUT = Path("runs/vprism04")
ARMS = ("jepa", "ce")
INTERVAL = 4
REPLAY_BATCHES = TOTAL // BATCH // INTERVAL


def make_head(arm):
    head = predictor()
    if arm == "ce":
        head[-1] = nn.Linear(32,8)
    elif arm != "jepa":
        raise ValueError(arm)
    return head


def replay_loss(logits, labels, teacher, temperature=2.):
    soft = F.kl_div(F.log_softmax(logits/temperature, -1),
                    F.softmax(teacher.detach()/temperature, -1), reduction="batchmean")
    return .5*F.cross_entropy(logits, labels) + .5*temperature**2*soft


@torch.no_grad()
def replay_cache(model):
    # The unmodified Ray computes all teacher logits before either student trains.
    rows = list(training(17, REPLAY_BATCHES))
    return [(x,m,y,forward(model,x,m)[0]) for x,m,y in batches(model, rows, 32)]


def fit(model, arm, gather, order, bank, replay, output=OUT):
    model.restore(BASE)
    torch.manual_seed(17)
    head = make_head(arm).cuda()
    opt = torch.optim.AdamW([dict(params=[p for p in model.encoder.parameters() if p.requires_grad],lr=2e-5),
                             dict(params=head.parameters(),lr=.001)], fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,TOTAL//BATCH)
    losses = []
    torch.cuda.synchronize()
    start = perf_counter()
    for step, idx in enumerate(order.split(BATCH),1):
        ids, mask, target = gather(idx)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
            pred = predict_latent(model,head,ids,mask).float()
        if arm == "jepa":
            loss = (pred-bank[target]).square().sum(-1).mean()
        else:
            loss = F.cross_entropy(pred.flatten(0,1),target.flatten())
        model.reader.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step % INTERVAL == 0:
            x, m, y, teacher = replay[step//INTERVAL-1]
            logits, _ = forward(model,x,m)
            replay_loss(logits,y,teacher).backward()
        opt.step()
        schedule.step()
        losses.append(loss.detach())
        if step == 1 or step%512 == 0:
            print(arm,step*BATCH,torch.stack(losses[-100:]).mean().item(),perf_counter()-start)
    torch.cuda.synchronize()
    seconds = perf_counter()-start
    save_file(model.tuning_state(),output/f"{arm}-17.safetensors")
    weights = head.state_dict()
    if arm == "jepa":
        weights["bank"] = bank
    save_file(weights,output/f"{arm}-head.safetensors")
    return dict(seconds=seconds,count=TOTAL,head=sum(p.numel() for p in head.parameters()),
                first100=torch.stack(losses[:100]).mean().item(),
                last100=torch.stack(losses[-100:]).mean().item())


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = NanoV3("joint",".ettin").restore(BASE).cuda()
    gather = corpus(model, "cuda")
    vectors = embed(Nano(".ettin").cuda().eval(), [f"Value: {i}." for i in range(8)])
    bank = F.normalize(vectors-vectors.mean(0))
    torch.manual_seed(17)
    order = torch.randperm(TOTAL,device="cuda")
    replay = replay_cache(model)
    report = dict(gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),
                  replay=len(replay)*32, pretrain={}, runs=[])
    # NanoV3.restore checks the trainable keys, including the reader. Exclude its
    # parameters from the optimizer while allowing gradients into the encoder.
    prior = {k:batches(model,v,64) for k,v in evaluation()}
    report["ray"] = evaluate(model,prior)
    for arm in ARMS:
        report["pretrain"][arm] = fit(model,arm,gather,order,bank,replay)
        report[arm] = evaluate(model,prior)
        print(arm,"retention",report[arm]["known"]["accuracy"])
    for kind in KINDS:
        tests = {name:batches(model,adaptation(kind,0,True,alt),64)
                 for name,alt in (("normal",False),("alternate",True))}
        for seed in (17,29,43):
            data = [v.cuda() for v in tokenize(model,adaptation(kind,seed))]
            for n in ((0,32,128,512) if seed==17 else (32,128,512)):
                for arm in ARMS:
                    model.restore(OUT/f"{arm}-17.safetensors")
                    if n:
                        adapt(model,data,seed,n)
                    scores = evaluate(model,tests)
                    report["runs"].append(dict(kind=kind,seed=seed,n=n,arm=arm,**scores))
            print("adapted",kind,seed)
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
