"""Exploratory external transfer. No optimization or feedback to the trainer."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

from brizolite.cli import ask
from brizolite.v3 import NanoV3
from experiments.ray8_demo import choose
from experiments.ray8_eval import intervals, legacy
from experiments.v8 import Ray, ROOT, CKPT, SEEDS


def validation(task):
    with ZipFile(ROOT/f"{task}.zip") as z:
        return [json.loads(row) for row in z.read(f"{task}/val.jsonl").splitlines()]


def main(old):
    torch.set_num_threads(1)
    rte,copa = validation("RTE"),validation("COPA")
    arm = "v65" if old else "v8"
    report = {}
    raw = {"rte":[],"copa":[]}
    for seed in SEEDS:
        model = (NanoV3("joint",".ettin").restore(Path(f"checkpoints/nano-v6.5/semantic/joint-{seed}.safetensors"))
                 if old else Ray().restore(seed))
        entail = []
        for row in rte:
            doc,q = row["premise"],"Does the text imply this? "+row["hypothesis"]
            p = legacy(model,doc,q) if old else model.score([doc],[q])[0]
            entail.append((p>=.5)==(row["label"]=="entailment"))
        correct = []
        for row in copa:
            options = [row["choice1"],row["choice2"]]
            doc = row["premise"]
            question = "Which is the more likely "+row["question"]+"?"
            if old:
                scores = ask(model,doc,question,options)["scores"]
            else:
                scores = choose(model,doc,question,options)
            correct.append(max(scores,key=scores.get)==options[row["label"]])
        raw["rte"].append(entail)
        raw["copa"].append(correct)
        report[seed] = dict(rte=float(np.mean(entail)),copa=float(np.mean(correct)))
    (ROOT/f"external-{arm}.json").write_text(json.dumps(raw))
    result = dict(n_rte=len(rte),n_copa=len(copa),seeds=report)
    if not old:
        prev = json.loads((ROOT/"external-v65.json").read_text())
        result["delta"] = {k:intervals(v,prev[k]) for k,v in raw.items()}
    print(result)
    (CKPT/f"external-{arm}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main("--baseline" in sys.argv)
