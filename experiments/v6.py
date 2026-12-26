"""Matched 17M continuations from v5.1 with single versus compound questions."""
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file

from brizolite.composition import generate
from experiments.v51 import NanoV3, SEEDS, corpus, fit, paired, load

BASELINE = Path("checkpoints/nano-v51/both")
OUT = Path("runs/v6")


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name()
    print(device,flush=True)
    replay = corpus()[6400:]
    OUT.mkdir(exist_ok=True,parents=True)
    results = dict(device=device, torch=torch.__version__,runs={})
    for arm in ("composition","atomic"):
        rows = list(generate(atomic=arm=="atomic")) + replay
        results[arm] = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
        folder = OUT/arm
        folder.mkdir(exist_ok=True)
        for kind in ("reader","joint"):
            model = NanoV3(kind,".ettin").cuda()
            bank = {"train":model.prepare(rows), "dev":model.prepare(load("dev")),
                    "criteria":model.prepare(list(paired("dev")))}
            for seed in SEEDS:
                name = f"{kind}-{seed}.safetensors"
                torch.manual_seed(seed)
                model.restore(BASELINE/name)
                start = monotonic()
                history = fit(model,bank,seed,False)
                torch.cuda.synchronize()
                elapsed = monotonic()-start
                save_file({k:v.cpu() for k,v in model.tuning_state().items()},folder/name)
                results["runs"][f"{arm}/{name}"] = dict(seconds=elapsed,validation=history)
                print(arm,kind,seed,round(elapsed,2),flush=True)
            del bank, model
    (OUT/"training.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
