"""Reproduce the two held-operation tests on CPU and inspect individual actions."""
import json

import torch

from experiments.prism_bench import ROOT, PATHS, NanoV3
from experiments.prism_data import evaluation, HELD, TEXT
from experiments.vprism import forward, tokenize


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    reference = {r["arm"]:r["scores"] for r in json.loads((ROOT/"results.json").read_text())["runs"]
                 if r["seed"] == 17}
    commands = {p:op for op in HELD for p in TEXT[op]}
    model = NanoV3("joint", ".ettin")
    output = {}
    for split, rows in evaluation():
        if split not in ("unseen", "both"):
            continue
        ops = [commands[r[0].split(" Request: ")[1]] for r in rows]
        batches = [tokenize(model, rows[i:i+32]) for i in range(0,len(rows),32)]
        for arm, path in PATHS.items():
            model.restore(path)
            correct = torch.cat([forward(model,x,m)[0].argmax(1)==y for x,m,y in batches])
            acc = correct.float().mean().item()
            assert abs(acc-reference[arm][split]["accuracy"]) < 1e-6
            output.setdefault(split,{})[arm] = {
                op:correct[[i for i,v in enumerate(ops) if v==op]].float().mean().item()
                for op in HELD}
    print(output)
    (ROOT/"actions-17.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
