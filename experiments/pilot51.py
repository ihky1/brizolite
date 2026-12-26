"""Time the identical Joint v5.1 pilot on CPU, MPS and CUDA, excluding downloads."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
import transformers
from safetensors.torch import save_file
from experiments.v51 import ARMS, BASELINE, NanoV3, corpus, diverse, fit, paired, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, choices=["cpu","cuda","mps"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("Apple MPS unavailable")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=args.device == "mps")
    gpu = args.device=="cuda"
    report = dict(device=torch.cuda.get_device_name() if gpu else args.device, torch=torch.__version__,
                  transformers=transformers.__version__, seed=17, steps=400)
    print(report, flush=True)

    def now():
        if gpu:
            torch.cuda.synchronize()
        elif args.device=="mps":
            torch.mps.synchronize()
        return perf_counter()

    start = now()
    rows = corpus(diverse)
    report["corpus_s"] = now()-start
    report["rows_sha256"] = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    start = now()
    model = NanoV3("joint",".ettin").to(args.device)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    bank = {"train": model.prepare(rows), "dev": model.prepare(load("dev")),
            "criteria": model.prepare(list(paired("dev")))}
    name = "joint-17.safetensors"
    torch.manual_seed(17)
    model.restore(BASELINE/name)
    report["prepare_s"] = now()-start
    print(report, flush=True)
    start = now()
    history = fit(model,bank,17,True,ARMS["both"])
    report["fit_with_validation_s"] = now()-start
    report["validation"] = history
    save_file(model.cpu().tuning_state(),args.out/name)
    report["sha256"] = sha256((args.out/name).read_bytes()).hexdigest()
    (args.out/"pilot.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["fit_with_validation_s"],report["sha256"],flush=True)


if __name__=="__main__":
    main()
