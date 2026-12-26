"""Balanced truth tables with matched mixed replay and two loss controls."""
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from brizolite.composition import generate as lights
from brizolite.logic61 import generate
from brizolite.semantic51 import diverse
from experiments.v6 import train

BASE = Path("checkpoints/nano-v61/logic")
OUT = Path("runs/v62")
ARMS = ("tables","balanced","mixed")


def replay(old):
    rng = Random(62)
    pairs = list(zip(*[iter(lights())]*4,strict=True))
    groups = rng.sample(pairs,600)+rng.sample(list(diverse()),400)
    return rng.sample(old,2400)+[r for group in groups for r in group]


def batches(bank,seed,step):
    # Every block is one fixed query, in truth assignment order 00,01,10,11.
    rng = Random(f"v62/{seed}/{step}")
    blocks = [i+j for i in range(0,6400,32) for j in range(8)]
    other = list(range(6400,12800))
    rng.shuffle(blocks)
    rng.shuffle(other)
    for k in range(0,1600,8):
        yield ([bank[i+j] for i in blocks[k:k+8] for j in (0,8,16,24)]
               + [bank[i] for i in other[k*4:k*4+32]])


def objective(losses,logits,rows,arm):
    if arm=="mixed":
        return losses.mean()
    # Yes/No share equal total weight per rule even for asymmetric tables.
    truth = torch.tensor([r["gold"]["logic"]=="true" for r in rows[:32]],
                         device=logits.device).reshape(8,4)
    positives = truth.sum(1,keepdim=True)
    weights = 2.0/torch.where(truth,positives,4-positives)
    loss = .5*((losses[:32].reshape(8,4)*weights).mean()+losses[32:].mean())
    if arm=="tables":
        # Penalize the weakest signed margin in each table, smoothly.
        margins = (logits[:32,0]-logits[:32,1]).reshape(8,4)
        signed = torch.where(truth,margins,-margins)
        worst = torch.logsumexp(-signed,dim=1)
        loss = loss + .15*F.softplus(worst).mean()
    return loss


if __name__=="__main__":
    train(lambda arm:generate(),BASE,OUT,ARMS,replay_fn=replay,batch_fn=batches,objective=objective)
