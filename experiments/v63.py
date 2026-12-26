"""Fine-tune the existing Nano first, then compare two fresh Joint models."""
import gc
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file

from brizolite.criteria import paired
from brizolite.logic61 import generate
from brizolite.metrics import winner
from brizolite.semantic import quartets
from brizolite.v3 import NanoV3
from experiments.eval_v5 import semantic_metrics
from experiments.eval_v6 import composition_metrics, generate as lights
from experiments.nli61 import summarize
from experiments.v3 import epoch, metrics
from experiments.v5 import SEEDS, corpus
from experiments.v62 import batches, replay

OUT = Path("runs/v63")
BASE = Path("checkpoints/nano-v6.2/mixed")
PATHS = {"nano":".ettin", "17m":".ettin", "68m":"runs/ettin68"}
EPOCHS = 3


def dataset():
    rows = list(generate()) + replay(corpus()[6400:])
    digest = sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    assert digest == json.loads((BASE.parent/"training.json").read_text())["mixed"]
    return rows,digest


def tests():
    for split in ("seen","transfer","alternate"):
        yield ("domains" if split=="transfer" else split),list(generate(split))
    yield "pairs",list(lights("pairs"))
    for split in ("transfer","reword"):
        yield split,list(paired(split))
    yield "unseen",[r for group in quartets(True) for r in group]


@torch.no_grad()
def evaluate(model, rows, split):
    bank = model.prepare(rows)
    return summarize_predictions(bank,epoch(model,bank),split)


def summarize_predictions(bank,pred,split):
    rows = [r for r,_ in bank]
    if split in ("seen","domains","alternate"):
        choices = [winner(pred[r["id"]]["logic"])=="true" for r in rows]
        return dict(**summarize(rows,choices),choices=choices)
    if split=="pairs":
        return composition_metrics(rows,pred)
    if split=="unseen":
        return semantic_metrics(rows,pred)
    return metrics(bank,pred)


def run(arm,rows):
    folder = OUT/arm
    folder.mkdir(parents=True,exist_ok=True)
    stats = {}
    torch.manual_seed(17)
    model = NanoV3("joint",PATHS[arm]).cuda().eval()
    original = {k:v.clone() for k,v in model.encoder.named_parameters() if v.requires_grad}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    bank = model.prepare(rows)
    torch.cuda.synchronize()
    prep = perf_counter()-start
    for seed in SEEDS:
        name = f"joint-{seed}.safetensors"
        torch.manual_seed(seed)
        if arm=="nano":
            model.restore(BASE/name)
        else:
            model.encoder.load_state_dict(original,strict=False)
            for layer in model.reader.score:
                if hasattr(layer,"reset_parameters"):
                    layer.reset_parameters()
        torch.cuda.synchronize()
        start = perf_counter()
        opt = torch.optim.AdamW([
            dict(params=model.reader.parameters(),lr=1e-4),
            dict(params=[v for v in model.encoder.parameters() if v.requires_grad],lr=1e-5)])
        for step in range(1,EPOCHS+1):
            order = [item for batch in batches(bank,seed,step) for item in batch]
            epoch(model,order,opt)
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        stats[seed] = dict(seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save_file({k:v.cpu() for k,v in model.tuning_state().items()},folder/name)
        print(arm,seed,stats[seed],flush=True)
        del opt,order
    del bank,original
    torch.cuda.empty_cache()
    for split,test in tests():
        for seed in SEEDS:
            model.restore(folder/f"joint-{seed}.safetensors")
            stats[seed][split] = evaluate(model,test,split)
        print(arm,split,flush=True)
    return dict(prep_seconds=prep,runs=stats)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows,digest = dataset()
    report = dict(device=torch.cuda.get_device_name(),torch=torch.__version__,data=digest,epochs=EPOCHS)
    for arm in PATHS:
        report[arm] = run(arm,rows)
        gc.collect()
        torch.cuda.empty_cache()
        (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
