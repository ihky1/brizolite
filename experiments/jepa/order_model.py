"""Frozen text prototypes and a joint predictor of latent order updates."""
import torch
from torch import nn
from torch.nn.functional import normalize

from .orders import FIELDS, VALUES


@torch.no_grad()
def embed(encoder, texts):
    rows = []
    for i in range(0, len(texts), 64):
        rows.extend(x[1:-1].mean(0) for x in encoder.encode(texts[i:i+64]))
    return torch.stack(rows)


def prototypes(encoder):
    result = []
    for field, values in zip(FIELDS, VALUES):
        vectors = embed(encoder, [f"{field}: {v}." for v in values])
        result.append(normalize(vectors - vectors.mean(0)))
    return result


def indices(states, device):
    return torch.tensor([[values.index(v) for values, v in zip(VALUES, state)]
                         for state in states], device=device)


def lookup(bank, ids):
    return torch.stack([vectors[ids[:, i]] for i, vectors in enumerate(bank)], 1)


def decode(bank, predicted):
    return torch.stack([(predicted[:, i] @ vectors.T).argmax(-1)
                        for i, vectors in enumerate(bank)], 1)


class OrderPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fact = nn.Linear(256, 16)
        self.command = nn.Linear(256, 96)
        self.update = nn.Sequential(nn.Linear(len(FIELDS)*16+96, 256), nn.GELU(),
                                    nn.Linear(256, 256), nn.GELU(),
                                    nn.Linear(256, len(FIELDS)*32))
        self.output = nn.Linear(32, 256, bias=False)

    def forward(self, state, command):
        x = torch.cat([self.fact(state * 16).flatten(1), self.command(command * 16)], 1)
        return state + self.output(self.update(x).reshape(len(x), len(FIELDS), 32))
