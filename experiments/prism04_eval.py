"""CPU verification of both exported checkpoints and direct future predictions."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from brizolite.v3 import NanoV3
from experiments.prism03_eval import labels
from experiments.prism03_data import adaptation, ACTIONS
from experiments.prism_data import evaluation
from experiments.vprism import evaluate, tokenize
from experiments.vprism03 import predict_latent
from experiments.vprism04 import ARMS, make_head

ROOT = Path("checkpoints/prism-v0.4")


def load(arm="jepa"):
    model = NanoV3("joint", ".ettin").restore(ROOT/f"{arm}-17.safetensors")
    weights = load_file(ROOT/f"{arm}-head.safetensors")
    bank = weights.pop("bank") if arm == "jepa" else None
    head = make_head(arm).eval()
    head.load_state_dict(weights)
    return model, head, bank


@torch.no_grad()
def predict(model, head, bank, texts):
    batch = model.tokenizer(texts, padding=True, return_tensors="pt")
    out = predict_latent(model, head, batch.input_ids, batch.attention_mask)
    logits = out if bank is None else out @ bank.T
    return logits.argmax(-1)


def metrics(before, target, pred):
    changed = (target != before).any(1)
    exact = (pred == target).all(1)
    return dict(count=len(exact), exact=exact.float().mean().item(),
                changed=exact[changed].float().mean().item(),
                noop=exact[~changed].float().mean().item(),
                pair=exact.view(-1,2).all(1).float().mean().item(),
                decision=((pred != before).any(1)==changed).float().mean().item())


def main():
    torch.set_num_threads(4)
    reference = json.loads((ROOT/"results.json").read_text())
    known = dict(evaluation())["known"]
    result = {"order_check": {}}
    for arm in ARMS:
        model, head, bank = load(arm)
        batches = [tokenize(model,known[i:i+48]) for i in range(0,len(known),48)]
        cpu = evaluate(model,{"known":batches})["known"]["accuracy"]
        gpu = reference[arm]["known"]["accuracy"]
        result["order_check"][arm] = dict(cpu=cpu, gpu=gpu, count=len(known))
        print(arm, "order accuracy CPU vs GPU", cpu, gpu)
        result[arm] = {}
        for kind in ACTIONS:
            texts = [row[0] for row in adaptation(kind,0,True)]
            before, target = map(torch.tensor,zip(*(labels(text,kind) for text in texts)))
            pred = torch.cat([predict(model,head,bank,texts[i:i+48]) for i in range(0,len(texts),48)])
            result[arm][kind] = metrics(before,target,pred)
            print(arm,kind,result[arm][kind])
    (ROOT/"direct.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
