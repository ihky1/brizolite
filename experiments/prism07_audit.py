"""Exploratory CPU-only inventory mask. Does not fit parameters or use operation labels."""
import json

import torch

from experiments.prism07_demo import Prism, ROOT
from experiments.prism07_data import scenarios, step
from experiments.prism07_model import features, Dynamics, constrained
from experiments.vprism07 import scores, simulate, MODES, ARMS
from safetensors.torch import load_file


@torch.inference_mode()
def run(model,heads,rows):
    n = len(rows)
    texts = [(names,r.text) for names,_,_,seq in rows for r in seq]
    ids = []
    for i in range(0,len(texts),128):
        group = texts[i:i+128]
        op,ptr = model.binder(*features([t for _,t in group],model.encoder,model.vocab,"cpu"))
        ids.extend(zip(op.argmax(-1).tolist(),ptr.tolist()))
    decoded = []
    for (names,text),(op,logits) in zip(texts,ids):
        decoded.append(constrained(names,text,op,logits))
    acts = torch.tensor([a or (4,0,0) for a in decoded]).view(n,-1,3)
    invalid = torch.tensor([a is None for a in decoded]).view(n,-1)
    gold = torch.tensor([r[2] for r in rows])
    result = dict(binding=((acts==gold).all(2)&~invalid).float().mean().item(),
                  invalid=invalid.float().mean().item())
    truth = []
    for _,state,seq,_ in rows:
        path = []
        for act in seq:
            state = step(state,act)
            path.append(state)
        truth.append(path)
    initial = torch.tensor([r[1] for r in rows])
    for arm,head in heads.items():
        result[arm] = scores(simulate(head,initial,acts),torch.tensor(truth),initial,invalid)
    return result


def main():
    torch.set_num_threads(4)
    heads = {}
    for arm in ARMS:
        weights = load_file(ROOT/f"{arm}.safetensors")
        heads[arm] = Dynamics(arm,weights["bank"]).eval()
        heads[arm].load_state_dict(weights)
    results = {}
    for mode in MODES:
        model = Prism(mode)
        results[mode] = {}
        for size in (2,4,8,16):
            rows = list(scenarios(size))
            results[mode][size] = run(model,heads,rows)
            print(mode,size,results[mode][size]["binding"],results[mode][size]["ce"][4]["exact"])
    (ROOT/"mask.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
