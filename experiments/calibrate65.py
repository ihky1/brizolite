"""Fit inverse temperature on calibration data alone, audit held-out probabilities."""
import json
from pathlib import Path
import numpy as np
from safetensors.torch import load_file, save_file

from brizolite.binding import groups
from brizolite.language65 import CAL, examples
from brizolite.logic61 import generate, worlds

OUT = Path("runs/v65")


def fit_temperature(margin,truth):
    # Convex binary NLL in inverse temperature. Keep the transformation monotone.
    low,high = .01,10.
    for _ in range(60):
        beta = (low+high)/2
        p = np.exp(-np.logaddexp(0,-beta*margin))
        if np.mean((p-truth)*margin)>0:
            high = beta
        else:
            low = beta
    return 1/beta


def metrics(margin,truth,temperature):
    z = margin/temperature
    hit = (margin>=0)==truth
    confidence = np.exp(-np.logaddexp(0,-abs(z)))
    bins = np.minimum((confidence*10).astype(int),9)
    ece = sum(abs(np.sum((confidence-hit)[bins==i])) for i in range(10))/len(hit)
    return dict(accuracy=float(hit.mean()),confidence=float(confidence.mean()),ece=float(ece),
                nll=float(np.logaddexp(0,z*(1-2*truth.astype(float))).mean()),
                brier=float(np.square(confidence-hit).mean()))


def logic_margins(data):
    import torch
    from brizolite.v3 import NanoV3
    from experiments.v65 import BASE
    torch.set_num_threads(4)
    rows = list(worlds(CAL,"cal"))
    with torch.inference_mode():
        model = NanoV3("joint",".ettin").eval()
        bank = model.prepare(rows)
        for arm,runs in data.items():
            for seed,run in runs.items():
                if "logic_cal" in run["margins"]:
                    continue
                model.restore((BASE if arm=="v64" else OUT/arm)/f"joint-{seed}.safetensors")
                values = []
                for i in range(0,len(bank),64):
                    logits = model([g for _,g in bank[i:i+64]])
                    values.extend((logits[:,0]-logits[:,1]).tolist())
                run["margins"]["logic_cal"] = values
            print("Calibrating",arm,flush=True)
    return np.array([r["gold"]["logic"]=="true" for r in rows])


def main():
    data = json.loads((OUT/"results.json").read_text())
    extra = Path("runs/v65r")
    if (extra/"results.json").exists():
        from shutil import copytree, copyfile
        more = json.loads((extra/"results.json").read_text())
        data["retain"] = more["retain"]
        copytree(extra/"retain",OUT/"retain",dirs_exist_ok=True)
        copyfile(extra/"training.json",OUT/"retention.json")
    logic_gold = logic_margins(data)
    splits = dict(cal=examples("cal"),natural=examples("test"),domains=generate("transfer"),
                  alternate=generate("alternate"),objects=(r for g in groups(True) for r in g))
    gold = {s:np.array([r["gold"]["logic"]=="true" for r in rows]) for s,rows in splits.items()}
    for arm,runs in data.items():
        for seed,run in runs.items():
            raw = {key:np.asarray(values) for key,values in run["margins"].items()}
            assert all(raw[k].shape==g.shape and np.isfinite(raw[k]).all() for k,g in gold.items())
            simple = fit_temperature(raw["cal"],gold["cal"])
            run["simple_temperature"] = simple
            t = fit_temperature(np.r_[raw["cal"],raw["logic_cal"]],np.r_[gold["cal"],logic_gold])
            run["temperature"] = t
            run["audit"] = {k:dict(raw=metrics(raw[k],g,1.),simple=metrics(raw[k],g,simple),scaled=metrics(raw[k],g,t))
                            for k,g in gold.items() if k!="cal"}
            pred = raw["natural"]>=0
            hit = pred==gold["natural"]
            run["natural"] = dict(accuracy=float(hit.mean()),both=float(hit.reshape(-1,2).all(1).mean()),
                                  flips=float((pred[::2]!=pred[1::2]).mean()))
            if arm!="v64":
                path = OUT/arm/f"joint-{seed}.safetensors"
                tmp = path.with_suffix(".tmp")
                save_file(load_file(path),tmp,metadata={"yes_no_temperature":str(t)})
                tmp.replace(path)
    (OUT/"results.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
