"""Verify grouping, effective label balance and worst-case gradient."""
from collections import Counter
import torch
from brizolite.composition import generate as lights
from brizolite.logic61 import OPS
from experiments.v62 import batches, generate, replay, objective
from experiments.v5 import corpus


def main():
    rows = list(generate())+replay(corpus()[6400:])
    assert len({r["id"] for r in rows})==12800
    assert Counter(r["op"] for r in rows[:6400]) == {op:800 for op in OPS}
    assert all(list(r["questions"]["logic"]["criteria"])==["true","false"] for r in rows[:6400])
    states = {r["state"] for r in rows}
    assert not states.intersection(r["state"] for r in generate("transfer"))
    old = list(lights("pairs"))
    overlap = {r["state"] for r in old} & states
    print("v6 lamp states repeated across generators:",len(overlap))
    held = {(r["state"],r["questions"]["logic"]["instructions"]) for r in old}
    assert not held.intersection((r["state"],r["questions"]["logic"]["instructions"])
                                 for r in rows if "logic" in r["questions"])
    for seed in (17,29,43):
        for epoch in (1,2):
            used = []
            for block in batches(rows,seed,epoch):
                used.extend(r["id"] for r in block)
                for i in range(0,32,4):
                    table = block[i:i+4]
                    assert len({r["questions"]["logic"]["instructions"] for r in table})==1
                    assert [r["source"][-2:] for r in table]==["00","01","10","11"]
                    assert len({r["source"][:-2] for r in table})==1
            assert len(used)==len(set(used))==12800
    losses = torch.ones(64,requires_grad=True)
    logits = torch.zeros(64,2,requires_grad=True)
    logits.data[0,0] = -4 if block[0]["gold"]["logic"]=="true" else 4
    objective(losses,logits,block,"tables").backward()
    for i in range(0,32,4):
        assert abs(sum(losses.grad[j].item() for j in range(i,i+4)
                       if block[j]["gold"]["logic"]=="true")-1/32)<1e-6
    assert logits.grad[0,0].abs()>logits.grad[1,0].abs()
    assert not logits.grad[32:].any()
    print("All batches, weights and gradients OK")


if __name__=="__main__":
    main()
