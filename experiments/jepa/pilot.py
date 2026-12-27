"""A small structured world with object, action and multi-step transfer tests."""
from itertools import product,combinations
from random import Random
from pathlib import Path
import json

import torch
from torch.nn.functional import mse_loss
from safetensors.torch import save_file
from .model import Transition,embed,VALUES,ACTIONS

OUT = Path("runs/jepa")
TRAIN = "red blue yellow green white orange purple pink black silver gold brown".split()
HELD = "copper violet bronze turquoise amber lime".split()
ALT = ("reverse the switch","switch on","switch off")
SEEDS = (17,29,43)


def step(state,slot,op):
    result = list(state)
    result[slot] = (1-state[slot],1,0)[op]
    return tuple(result)


def worlds():
    triples = list(combinations(range(len(TRAIN)),3))
    Random(7).shuffle(triples)
    held = list(combinations(range(len(TRAIN),len(TRAIN)+len(HELD)),3))
    return dict(train=triples[:-20],known=triples[-20:],fresh=held)


def rows(triples):
    records = []
    for keys,state,slot,op in product(triples,product(range(2),repeat=3),range(3),range(3)):
        records.append([*keys,*state,slot,op,*step(state,slot,op)])
    return torch.tensor(records)


def bank():
    names = TRAIN+HELD
    z = embed([*names,*VALUES,*ACTIONS,*ALT])
    n = len(names)
    # Center each field using only the training vocabulary.
    keys = z[:n]-z[:len(TRAIN)].mean(0)
    values = z[n:n+2]-z[n:n+2].mean(0)
    ops = z[n+2:]-z[n+2:n+5].mean(0)
    return keys,values,ops


def predict(net,b,data,alt=False,wrong=False):
    keys,values,ops = b
    address = (data[:,6]+int(wrong))%3
    return net(keys[data[:,:3]],values[data[:,3:6]],keys[data.gather(1,address[:,None]).flatten()],
               ops[data[:,7]+3*int(alt)])


def decode(z,values):
    return (z.unsqueeze(-2)-values).square().mean(-1).argmin(-1)


@torch.no_grad()
def evaluate(net,b,data,alt=False,wrong=False):
    _,values,_ = b
    pred = predict(net,b,data,alt,wrong)
    bits = decode(pred,values)
    correct = bits==data[:,8:]
    selected = torch.arange(3)[None]==data[:,6:7]
    changed = (data[:,3:6]!=data[:,8:]).any(1)
    def avg(x):
        return x.double().mean().item()
    exact = correct.all(1)
    err = (pred-values[data[:,8:]]).square().mean((1,2))
    # Counterfactual observation: an untouched object spontaneously flips.
    anomaly = data[:,8:].clone()
    idx = (data[:,6]+1)%3
    anomaly[torch.arange(len(idx)),idx] ^= 1
    bad = (pred-values[anomaly]).square().mean((1,2))
    return dict(exact=avg(exact),changed=avg(exact[changed]),other=avg(correct[~selected]),
                target=avg(correct[selected]),mse=avg(err),anomaly_ranking=avg(bad>err),
                **{name:avg(exact[data[:,7]==i]) for i,name in enumerate(ACTIONS)})


@torch.no_grad()
def rollout(net,b,data):
    # Feed the predicted vector back directly, without snapping it to on/off.
    keys,values,ops = b
    state = data[:,3:6].clone()
    z = values[state]
    rng = torch.Generator().manual_seed(7)
    indices = torch.arange(len(data))
    result = {}
    for t in range(1,21):
        slot,op = torch.randint(3,(2,len(data)),generator=rng)
        z = net(keys[data[:,:3]],z,keys[data[indices,slot]],ops[op])
        state[indices,slot] = torch.where(op==0,1-state[indices,slot],2-op)
        if t in (1,5,10,20):
            result[t] = (decode(z,values)==state).all(1).double().mean().item()
    return result


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    b = bank()
    train,known,fresh = [rows(t) for t in worlds().values()]
    report = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Transition()
        opt = torch.optim.AdamW(net.parameters(),lr=.004)
        for _ in range(600):
            data = train[torch.randint(len(train),(96,))]
            loss = mse_loss(predict(net,b,data),b[1][data[:,8:]])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        save_file(net.state_dict(),OUT/f"transition-{seed}.safetensors")
        report[seed] = dict(known=evaluate(net,b,known),fresh=evaluate(net,b,fresh),
            paraphrase=evaluate(net,b,fresh,alt=True),wrong=evaluate(net,b,fresh,wrong=True),
            rollout=rollout(net,b,fresh[::9]))
        print(seed,report[seed]["fresh"]["exact"],report[seed]["paraphrase"]["exact"],report[seed]["rollout"],flush=True)
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
