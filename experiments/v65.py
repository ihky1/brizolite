"""Semantic generalization and replay, with a fact-matched plain control."""
import json
import os
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from safetensors.torch import save_file
from brizolite.language65 import examples
from brizolite.semantic51 import diverse
from experiments.v63 import lights
from experiments.v64 import NanoV3, SEEDS, corpus, generate, groups, fit, load, paired, benchmark

BASE = Path("checkpoints/nano-v6.4/binding")
OUT = Path("runs/v65")
ARMS = ("plain","semantic")


def replay():
    rng = Random(65)
    def sample(rows,width,count):
        blocks = list(zip(*[iter(rows)]*width,strict=True))
        return [r for g in rng.sample(blocks,count) for r in g]
    return (sample((r for g in diverse() for r in g),4,800)
            +sample(generate(),32,75)+sample((r for g in groups() for r in g),16,100)
            +sample(lights(),4,200)+rng.sample(corpus()[6400:],1600))


def batches(bank,seed,step):
    data = list(bank)
    Random(f"65/{seed}/{step}").shuffle(data)
    for i in range(0,len(data),64):
        yield data[i:i+64]


def dataset(old,arm):
    rows = list(examples(plain=arm=="plain"))+old
    assert len(rows)==len({r["id"] for r in rows})==12800
    reserved = {r["state"] for split in ("test","cal") for r in examples(split)}
    assert not reserved.intersection(r["state"] for r in rows)
    if arm=="retain":
        pairs = list(zip(*[iter(paired("train"))]*2,strict=True))
        rows += [dict(r,id="revisit-"+r["id"]) for g in Random(65).sample(pairs,1600) for r in g]
        assert len({r["id"] for r in rows})==16000
        assert not reserved.intersection(r["state"] for r in rows)
    return rows


def main(arms=ARMS,out=OUT):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    old = replay()
    model = NanoV3("joint",".ettin").cuda()
    training = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,runs={})
    for arm in arms:
        rows = dataset(old,arm)
        training[arm] = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        bank = {"train":model.prepare(rows),"dev":model.prepare(load("dev")),
                "criteria":model.prepare(list(paired("dev")))}
        folder = out/arm
        folder.mkdir(parents=True,exist_ok=True)
        for seed in SEEDS:
            name = f"joint-{seed}.safetensors"
            torch.manual_seed(seed)
            model.restore(BASE/name)
            start = perf_counter()
            history = fit(model,bank,seed,False,batch_fn=batches,lr_scale=.35 if arm=="retain" else 1.)
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            save_file({k:v.cpu() for k,v in model.tuning_state().items()},folder/name)
            training["runs"][f"{arm}/{seed}"] = dict(seconds=elapsed,validation=history)
            print(arm,seed,elapsed,flush=True)
        del bank
    (out/"training.json").write_text(json.dumps(training,indent=2)+"\n")
    paths = {"v64":BASE,**{arm:out/arm for arm in arms}}
    extra = [("cal",list(examples("cal"))),("natural",list(examples("test")))]
    (out/"results.json").write_text(json.dumps(benchmark(model,paths,extra),indent=2)+"\n")


if __name__=="__main__":
    main()
