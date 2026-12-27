"""Decode the latent future on CPU. No downstream labels or training required."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from brizolite.v3 import NanoV3
from experiments.prism03_data import ACTIONS, WORLDS, adaptation, command, transition
from experiments.vprism03 import predict_latent, predictor

ROOT = Path("checkpoints/prism-v0.3")


def load():
    model = NanoV3("joint",".ettin").restore(ROOT/"prism03-17.safetensors")
    weights = load_file(ROOT/"predictor.safetensors")
    bank = weights.pop("bank")
    head = predictor().eval()
    head.load_state_dict(weights)
    return model, head, bank


@torch.no_grad()
def predict(model, head, bank, texts):
    batch = model.tokenizer(texts, padding=True, return_tensors="pt")
    z = predict_latent(model, head, batch.input_ids, batch.attention_mask)
    return (z @ bank.T).argmax(-1)


def labels(text, kind):
    prefix, request = text.split(". ")
    w = next(i for i,world in enumerate(WORLDS) if prefix.startswith(world[0]))
    state = tuple(int(s.split()[-1]) for s in prefix.split(": ")[1].split(", "))
    action = next(a for a in ACTIONS[kind] if command(w,a) == request)
    return state, transition(state, action)


def main():
    torch.set_num_threads(4)
    model, head, bank = load()
    results = {}
    for kind in ACTIONS:
        texts = [row[0] for row in adaptation(kind,0,True)]
        before, target = map(torch.tensor,zip(*(labels(text,kind) for text in texts)))
        pred = torch.cat([predict(model,head,bank,texts[i:i+48]) for i in range(0,len(texts),48)])
        active = (target != before).any(1)
        exact = (pred == target).all(1)
        results[kind] = dict(count=len(texts),copy=(~active).float().mean().item(),
                             exact=exact.float().mean().item(),changed=exact[active].float().mean().item(),
                             noop=exact[~active].float().mean().item())
    print(results)
    (ROOT/"latent.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
