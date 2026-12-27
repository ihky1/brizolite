"""Action-conditioned prediction in a frozen text representation space."""
import torch
from torch import nn
from torch.nn.functional import normalize

from brizolite.nano import Nano

VALUES = ("off", "on")
ACTIONS = ("toggle", "turn on", "turn off")


@torch.no_grad()
def embed(texts, path=".ettin"):
    # The same frozen encoder supplies context and target. No decoder or EMA copies.
    encoder = Nano(path).eval()
    vectors = encoder.encode(texts)
    return torch.stack([x[1:-1].mean(0) for x in vectors])


class Transition(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.update = nn.Sequential(nn.Linear(512,96), nn.GELU(), nn.Linear(96,256))

    def forward(self, keys, state, address, action):
        # Each object receives a fraction of a predicted latent update.
        similarity = (normalize(keys,dim=-1)*normalize(address,dim=-1)[:,None]).sum(-1)
        weights = (similarity*self.scale.exp()).softmax(-1)
        op = action[:,None].expand_as(state)
        change = self.update(torch.cat([state,op],-1))
        return state+weights[...,None]*change
