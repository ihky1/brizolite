"""Harder variant: encode whole commands and facts. No explicit object key."""
import json
from itertools import product
from statistics import mean

import torch
from torch.nn.functional import mse_loss
from safetensors.torch import save_file
from .model import Transition,embed,VALUES
from .pilot import TRAIN,HELD,SEEDS,OUT,rows,worlds

FORMS = ("Toggle the {} lamp.", "Turn on the {} lamp.", "Turn off the {} lamp.",
         "Reverse the state of the {} lamp.", "Switch the {} lamp on.", "Switch the {} lamp off.")


def bank():
    names = TRAIN+HELD
    facts = [f"The {k} lamp is {v}." for k,v in product(names,VALUES)]
    commands = [form.format(k) for k,form in product(names,FORMS)]
    z = embed(facts+commands)
    f = z[:len(facts)].reshape(len(names),2,-1)
    c = z[len(facts):].reshape(len(names),6,-1)
    return f-f[:len(TRAIN)].mean((0,1)),c-c[:len(TRAIN),:3].mean((0,1))


def unpack(b,data,alt=False,wrong=False):
    f,c = b
    ids = data[:,:3]
    obj = ids.gather(1,((data[:,6:7]+int(wrong))%3)).flatten()
    command = c[obj,data[:,7]+int(alt)*3]
    return f[ids,data[:,3:6]],command,f[ids,data[:,8:]]


def predict(net,x,command):
    return net(x,x,command,command)


@torch.no_grad()
def evaluate(net,b,data,alt=False,wrong=False):
    x,command,target = unpack(b,data,alt,wrong)
    z = predict(net,x,command)
    # Candidates only enter after prediction. Decode via closest state of each lamp.
    bits = (z.unsqueeze(2)-b[0][data[:,:3]]).square().mean(-1).argmin(-1)
    correct = bits==data[:,8:]
    selected = torch.arange(3)[None]==data[:,6:7]
    changed = (data[:,3:6]!=data[:,8:]).any(1)
    def avg(v):
        return v.double().mean().item()
    bad = data[:,8:].clone()
    bad[torch.arange(len(data)),(data[:,6]+1)%3] ^= 1
    error = (z-target).square().mean((1,2))
    anomaly = (z-b[0][data[:,:3],bad]).square().mean((1,2))
    return dict(exact=avg(correct.all(1)),target=avg(correct[selected]),other=avg(correct[~selected]),
                changed=avg(correct.all(1)[changed]),mse=avg(error),anomaly_ranking=avg(anomaly>error))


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
            x,command,target = unpack(b,data)
            loss = mse_loss(predict(net,x,command),target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        save_file(net.state_dict(),OUT/f"text-{seed}.safetensors")
        report[seed] = dict(known=evaluate(net,b,known),fresh=evaluate(net,b,fresh),
            paraphrase=evaluate(net,b,fresh,alt=True),wrong=evaluate(net,b,fresh,wrong=True))
    (OUT/"text.json").write_text(json.dumps(report,indent=2)+"\n")
    for name in report[17]:
        print(name,{k:round(mean(r[name][k] for r in report.values()),4) for k in report[17][name]})


if __name__=="__main__":
    main()
