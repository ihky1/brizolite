"""Neural slot updates with explicit identity matches and session-owned state."""
import re
from random import Random
import torch
from torch import nn
import torch.nn.functional as F

POS = ('add','include','restore','insert','supply')
NEG = ('remove','discard','withdraw','delete','drop')
VOCAB = ('?',)+POS+NEG+('please','now','the','instead','kindly','first','then')
INDEX = {t:i for i,t in enumerate(VOCAB)}


def features(names,command,normalize=True):
    names = tuple(n.lower() for n in names)
    words = re.findall(r'[a-z]+',command.lower())
    if not words or len(words)>12:
        raise ValueError('Expected a single short edit')
    matches = [w for w in words if w in names]
    if len(matches)!=1 or sum(w in POS+NEG for w in words)!=1 or any(w not in INDEX and w not in names for w in words):
        raise ValueError('Unsupported object or command')
    if normalize:
        words = [w for w in words if w not in ('please','kindly','the','now')]
    return [[[INDEX.get(w,0),int(w==name)] for w in words]+[[0,0]]*(12-len(words)) for name in names]


class SlotWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(len(VOCAB),16,padding_idx=0)
        self.update = nn.Sequential(nn.Linear(18,48),nn.GELU(),nn.Linear(48,2))

    def forward(self,x,old):
        words = self.words(x[...,0]).sum(-2)
        hit = x[...,1].amax(-1)
        return self.update(torch.cat([words,hit[...,None],old[...,None]],-1))


class World:
    def __init__(self,writer,names,values):
        names = tuple(names)
        if (len(names)!=len(values) or len(set(n.lower() for n in names))!=len(names) or not names
            or any(not re.fullmatch('[a-zA-Z]+',n) or n.lower() in INDEX for n in names)
            or any(v not in (0,1) for v in values)):
            raise ValueError('Invalid object slots')
        self.writer,self.names = writer,names
        self.values = torch.tensor(values,dtype=torch.float32,device=next(writer.parameters()).device)

    @torch.no_grad()
    def apply(self,command,normalize=True):
        x = torch.tensor(features(self.names,command,normalize),device=self.values.device)
        self.values = self.writer(x,self.values).argmax(-1).float()
        return self.snapshot()

    def snapshot(self):
        return dict(zip(self.names,map(int,self.values.tolist())))


def samples(n,seed,slots=4):
    rng = Random(seed)
    names = tuple('desk chair bag coin key pass mug card'.split()[:slots])
    for _ in range(n):
        old = [rng.randrange(2) for _ in names]
        idx = rng.randrange(len(names))
        val = rng.randrange(2)
        cmd = rng.choice(('', 'please ','kindly '))+rng.choice(POS if val else NEG)+' '+names[idx]+rng.choice(('', ' now'))
        new = old.copy()
        new[idx] = val
        yield features(names,cmd,normalize=False),old,new


def train_writer():
    writer = SlotWriter().cuda()
    x,old,y = [torch.tensor(v,device='cuda') for v in zip(*samples(16384,17))]
    opt = torch.optim.AdamW(writer.parameters(),lr=.008)
    for _ in range(4):
        for i in torch.randperm(len(x),device='cuda').split(128):
            opt.zero_grad()
            loss = F.cross_entropy(writer(x[i],old[i].float()).flatten(0,1),y[i].flatten())
            loss.backward()
            opt.step()
    return writer.eval()
