"""One independent job per seed, matched to v5 starts and batches."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file

from brizolite.criteria import paired
from brizolite.semantic51 import diverse
from brizolite.train import load
from brizolite.v3 import NanoV3
from experiments.v5 import BASELINE, BASE, corpus, fit, SEEDS

OUT = Path("runs/v51")
ARMS = {"both": (.25,.1), "change": (.25,0), "stable": (0,.1), "nll": (0,0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--device", choices=("cpu","cuda","mps"), default="cpu")
    parser.add_argument("--kind", choices=("reader","joint"))
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Enable a GPU accelerator first.")
        print(torch.cuda.get_device_name(), flush=True)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Apple MPS unavailable")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=args.device == "mps")
    rows = corpus(diverse)
    seed = args.seed
    start = monotonic()
    for kind in ("reader","joint"):
        if args.kind and args.kind != kind:
            continue
        model = NanoV3(kind,args.base).to(args.device)
        bank = {"train":model.prepare(rows), "dev":model.prepare(load("dev")),
                "criteria":model.prepare(list(paired("dev")))}
        name = f"{kind}-{seed}.safetensors"
        for arm, weights in ARMS.items():
            if args.arm and args.arm != arm:
                continue
            folder = OUT/arm
            folder.mkdir(exist_ok=True,parents=True)
            if (folder/name).exists():
                continue
            torch.manual_seed(seed)
            model.restore(BASELINE/name)
            history = fit(model,bank,seed,any(weights),weights)
            (folder/f"{kind}-{seed}.json").write_text(json.dumps(history,indent=2)+"\n")
            temporary = folder/(name+".tmp")
            save_file(model.tuning_state(),temporary)
            temporary.replace(folder/name)
            print(kind,seed,arm,round(monotonic()-start),flush=True)
        del bank


if __name__ == "__main__":
    main()
