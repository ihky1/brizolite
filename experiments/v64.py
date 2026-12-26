"""Joint 17M. Same binding groups and mixed replay with/without auxiliary losses."""
import json
import os
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from brizolite.binding import groups
from experiments.probe63 import probes
from experiments.v63 import NanoV3, SEEDS, corpus, epoch, summarize_predictions, generate, replay, tests, winner
from experiments.v5 import fit, load, paired

BASE = Path("checkpoints/nano-v6.3/nano")
OUT = Path("runs/v64")
ARMS = ("nll","binding")


def dataset():
    rng = Random(64)
    new = [r for g in groups() for r in g]
    old = rng.sample(list(generate()),3200)+rng.sample(replay(corpus()[6400:]),3200)
    rows = new+old
    assert len({r["id"] for r in rows})==12800
    held = {r["state"] for g in groups(True) for r in g} | {r["state"] for r in probes()}
    assert not held.intersection(r["state"] for r in rows)
    return rows


def batches(bank,seed,step):
    rng = Random(f"binding64/{seed}/{step}")
    blocks = list(range(0,6400,16))
    other = list(range(6400,12800))
    rng.shuffle(blocks)
    rng.shuffle(other)
    for i in range(200):
        yield ([r for j in blocks[2*i:2*i+2] for r in bank[j:j+16]]
               + [bank[k] for k in other[i*32:i*32+32]])


def penalties(m):
    # Axes: group, A, B, extras, queried object. Margin = yes minus no.
    x,y = m.unbind(-1)
    counter = (F.softplus(2-x.diff(dim=1)).mean()+F.softplus(2-y.diff(dim=2)).mean())/2
    invariant = (m.sigmoid().diff(dim=3).square().mean()
                 + x.sigmoid().diff(dim=2).square().mean()
                 + y.sigmoid().diff(dim=1).square().mean())/3
    binding = (F.softplus(2-(x[:,1,0]-y[:,1,0])).mean()
               + F.softplus(2-(y[:,0,1]-x[:,0,1])).mean())/2
    return binding,invariant,counter


def objective(losses,logits,rows,arm):
    if arm=="nll":
        return losses.mean()
    b,d,c = penalties((logits[:32,0]-logits[:32,1]).reshape(-1,2,2,2,2))
    return losses.mean()+.12*b+.5*d+.12*c


def scores(rows,choices):
    pred = torch.tensor(choices).reshape(-1,2,2,2,2)
    truth = torch.tensor([r["gold"]["logic"]=="true" for r in rows]).reshape_as(pred)
    hit = pred==truth
    def avg(t):
        return t.double().mean().item()
    both = hit.all(-1)
    return dict(accuracy=avg(hit),binding=avg(both[:,[0,1],[1,0]]),
                stable_correct=avg(hit.all(3)),flips=avg(pred[:,:,:,0]!=pred[:,:,:,1]),
                counter_correct=(avg(hit[...,0].all(1))+avg(hit[...,1].all(2)))/2,
                complete=avg(hit.flatten(1).all(1)),choices=choices)


@torch.no_grad()
def benchmark(model,paths=None,extra=()):
    results = {}
    paths = paths or dict(v63=BASE,nll=OUT/"nll",binding=OUT/"binding")
    for arm,folder in paths.items():
        results[arm] = {}
        for seed in SEEDS:
            results[arm][seed] = {}
    for split,rows in [("objects",[r for g in groups(True) for r in g]),("probe",list(probes())),*tests(),*extra]:
        bank = model.prepare(rows)
        for arm,folder in paths.items():
            for seed in SEEDS:
                model.restore(folder/f"joint-{seed}.safetensors")
                margins = []
                if extra and split in ("cal","natural","novel","familiar","logic_cal","objects","domains","alternate"):
                    def collect(module,inputs,out):
                        margins.extend((out[:,0]-out[:,1]).tolist())
                    hook = model.reader.register_forward_hook(collect)
                    try:
                        pred = epoch(model,bank)
                    finally:
                        hook.remove()
                    assert len(margins)==len(rows)
                    results[arm][seed].setdefault("margins",{})[split] = margins
                    if split in ("cal","natural","novel","familiar","logic_cal"):
                        continue
                else:
                    pred = epoch(model,bank)
                if split in ("objects","probe"):
                    choices = [winner(pred[r["id"]]["logic"])=="true" for r in rows]
                    if split=="objects":
                        report = scores(rows,choices)
                    else:
                        hits = [p==(r["gold"]["logic"]=="true") for r,p in zip(rows,choices)]
                        report = dict(clean=sum(hits[::2])/384,extra=sum(hits[1::2])/384,
                                      flips=sum(a!=b for a,b in zip(choices[::2],choices[1::2]))/384)
                else:
                    report = summarize_predictions(bank,pred,split)
                results[arm][seed][split] = report
        print(split,flush=True)
    return results


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows = dataset()
    model = NanoV3("joint",".ettin").cuda()
    bank = {"train":model.prepare(rows),"dev":model.prepare(load("dev")),
            "criteria":model.prepare(list(paired("dev")))}
    training = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,
                    digest=sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),runs={})
    for arm in ARMS:
        folder = OUT/arm
        folder.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            name = f"joint-{seed}.safetensors"
            torch.manual_seed(seed)
            model.restore(BASE/name)
            start = perf_counter()
            history = fit(model,bank,seed,False,batch_fn=batches,objective=objective,arm=arm)
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            save_file({k:v.cpu() for k,v in model.tuning_state().items()},folder/name)
            training["runs"][f"{arm}/{seed}"] = dict(seconds=elapsed,validation=history)
            print(arm,seed,elapsed,flush=True)
    del bank
    (OUT/"training.json").write_text(json.dumps(training,indent=2)+"\n")
    (OUT/"results.json").write_text(json.dumps(benchmark(model),indent=2)+"\n")


if __name__=="__main__":
    main()
