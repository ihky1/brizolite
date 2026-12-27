"""Factorial comparison. Train one binder per input and one transition per objective."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from brizolite.nano import Nano, REV
from experiments.jepa.order_model import embed
from experiments.prism07_data import OPS, WORD, UNARY, training_rows, scenarios, step, command
from experiments.prism07_model import Binder, Dynamics, features, resolve
from experiments.vprism06 import objective
from experiments.prism05_data import interventions, NEW_WORLDS
from experiments.prism03_data import WORLDS
from random import Random

OUT = Path("runs/vprism07")
DEVICE = "cuda"
HORIZONS = (1,4,8,32,100)
MODES = ("ettin","linear")
ARMS = ("ce","jepa")


def count(model):
    return sum(p.numel() for p in model.parameters())


def train_binding(rows,mode,encoder,vocab):
    torch.manual_seed(17)
    model = Binder(mode,len(vocab)+2).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.002 if encoder else .04,fused=True)
    start = perf_counter()
    parts = [features([r.text for r in rows[i:i+128]],encoder,vocab,DEVICE)
             for i in range(0,len(rows),128)]
    x,valid = (torch.cat(v) for v in zip(*parts))
    del parts
    targets = torch.tensor([[r.op,r.a,r.b] for r in rows],device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    for epoch in range(10):
        for idx in torch.randperm(len(rows),device=DEVICE,generator=gen).split(256):
            op,ptr = model(x[idx],valid[idx])
            y = targets[idx]
            loss = F.cross_entropy(op,y[:,0])+F.cross_entropy(ptr.flatten(0,1),y[:,1:].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.cuda.synchronize()
    stats = dict(seconds=perf_counter()-start,trainable=count(model),last_loss=loss.item())
    save_file(model.state_dict(),OUT/f"{mode}.safetensors")
    return model.eval(),stats


def paired_batch(size,length,gen):
    def draw(n,*shape):
        return torch.randint(n,shape,device=DEVICE,generator=gen)
    initial = draw(8,128,size).repeat_interleave(2,0)
    op = draw(len(OPS),128,length).repeat_interleave(2,0)
    op[1::2,0] = (op[1::2,0]+1+draw(len(OPS)-1,128))%len(OPS)
    a = draw(size,128,length).repeat_interleave(2,0)
    b = (a+1+draw(size-1,128,length).repeat_interleave(2,0))%size
    b = torch.where((op>=4)&(op<8),a,b)
    actions = torch.stack([op,a,b],2)
    return initial,actions


def local_table():
    # Simulator labels for the two referenced slots. The network receives no lookup table.
    return torch.tensor([[[step((x,y),(k,0,0 if k in UNARY else 1))
                           for y in range(8)] for x in range(8)] for k in range(len(OPS))],device=DEVICE)


def labels(initial,actions,table):
    state = initial
    rows = torch.arange(len(state),device=state.device)
    history = []
    for action in actions.unbind(1):
        op,a,b = action.unbind(1)
        output = table[op,state[rows,a],state[rows,b]]
        state = state.clone()
        state[rows,b] = output[:,1]
        state[rows,a] = output[:,0]
        history.append(state)
    return torch.stack(history,1)


def train_transition(arm,bank):
    torch.manual_seed(17)
    model = Dynamics(arm,bank).cuda()
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,fused=True)
    steps = 2400
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0002)
    table = local_table()
    start = perf_counter()
    for i in range(steps):
        s,a = paired_batch(2+i%15,1+i%4,gen)
        y = labels(s,a,table)
        raw,p = model(s,a)
        loss = objective(arm,raw,p,y,bank)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (i+1)%800==0:
            print(arm,i+1,loss.item())
    torch.cuda.synchronize()
    stats = dict(seconds=perf_counter()-start,trainable=count(model),last_loss=loss.item())
    save_file(model.state_dict(),OUT/f"{arm}.safetensors")
    return model.eval(),stats


@torch.no_grad()
def bind(model,encoder,vocab,texts):
    outputs = []
    for i in range(0,len(texts),128):
        scores,ptr = model(*features(texts[i:i+128],encoder,vocab,DEVICE))
        outputs.append(torch.cat([scores.argmax(1,keepdim=True),ptr.argmax(2)],1))
    return torch.cat(outputs).tolist()


def truth(rows):
    paths = []
    for _,state,actions,_ in rows:
        path = []
        for act in actions:
            state = step(state,act)
            path.append(state)
        paths.append(path)
    return torch.tensor(paths,device=DEVICE)


def decoded(rows,model,encoder,vocab):
    ids = iter(bind(model,encoder,vocab,[r.text for *_,seq in rows for r in seq]))
    guesses,invalid = [],[]
    for names,_,_,seq in rows:
        acts = [resolve(names,r.text,next(ids)) for r in seq]
        invalid.append([a is None for a in acts])
        guesses.append([a or (4,0,0) for a in acts])
    return torch.tensor(guesses,device=DEVICE),torch.tensor(invalid,device=DEVICE)


@torch.no_grad()
def simulate(model,initial,actions):
    return model(initial,actions,hard=True)[1].argmax(-1)


def rate(x):
    return x.float().mean().item()


def scores(pred,target,initial,invalid):
    # Invalid commands invalidate the whole remaining trajectory, including accidental matches.
    ok = invalid.cumsum(1)==0
    correct = (pred==target).all(2)&ok
    full = correct.int().cumprod(1).bool()
    out = {}
    for n in HORIZONS:
        if n>pred.size(1):
            continue
        i = n-1
        changed = (target[:,i]!=initial).any(1)
        out[n] = dict(exact=rate(correct[:,i]),path=rate(full[:,i]),valid=rate(ok[:,i]),
                      changed=rate(correct[changed,i]),copy=rate(~changed))
    return out


def evaluate(rows,models,heads,encoder,vocab):
    target = truth(rows)
    initial = torch.tensor([r[1] for r in rows],device=DEVICE)
    gold = torch.tensor([r[2] for r in rows],device=DEVICE)
    report = {}
    for mode in ("oracle",*MODES):
        if mode=="oracle":
            acts,invalid = gold,torch.zeros_like(gold[:,:,0],dtype=torch.bool)
        else:
            acts,invalid = decoded(rows,models[mode],encoder if mode=="ettin" else None,vocab)
        match = (acts==gold).all(2)&~invalid
        report[mode] = dict(binding=rate(match),invalid=rate(invalid),
                            operation=rate((acts[:,:,0]==gold[:,:,0])&~invalid),
                            per_op=[rate(match[gold[:,:,0]==k]) for k in range(len(OPS))])
        for arm in ARMS:
            report[mode][arm] = scores(simulate(heads[arm],initial,acts),target,initial,invalid)
    return report


def causal(models,heads,encoder,vocab):
    rng = Random(2707)
    result = {}
    for length in (2,3,4):
        rows,slots = [],[]
        for w in NEW_WORLDS:
            names = WORLDS[w][1].split()
            for _,s,p,q,dst in interventions(w,length):
                slots.append(dst)
                for seq in (p,q):
                    actions = [(OPS.index((k,n)),a,b) for k,a,b,n in seq]
                    rows.append((names,s,actions,[command(rng,names,a,True) for a in actions]))
        target = truth(rows)[:,-1].view(-1,2,4)
        ix = torch.arange(len(slots),device=DEVICE)
        dst = torch.tensor(slots,device=DEVICE)
        actual = target[ix,0,dst]!=target[ix,1,dst]
        initial = torch.tensor([r[1] for r in rows],device=DEVICE)
        result[length] = {}
        for mode in MODES:
            acts,bad = decoded(rows,models[mode],encoder if mode=="ettin" else None,vocab)
            valid = ~bad.view(len(slots),-1).any(1)
            for arm in ARMS:
                pred = simulate(heads[arm],initial,acts)[:,-1].view(-1,2,4)
                guess = pred[ix,0,dst]!=pred[ix,1,dst]
                result[length][mode+"-"+arm] = dict(effect=rate((actual==guess)&valid),
                                                    exact=rate((pred==target).flatten(1).all(1)&valid))
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    rows = list(training_rows())
    vocab = {w:i+2 for i,w in enumerate(sorted({w.lower() for r in rows for w in WORD.findall(r.text)}))}
    (OUT/"vocab.json").write_text(json.dumps(vocab,indent=2)+"\n")
    encoder = Nano(".ettin").cuda().eval()
    vectors = embed(encoder,[f"Value: {i}." for i in range(8)])
    bank = F.normalize(vectors-vectors.mean(0))
    report = dict(gpu=torch.cuda.get_device_name(),revision=REV,encoder=count(encoder.encoder),
                  digest=sha256(repr(rows).encode()).hexdigest(),training={})
    models,heads = {},{}
    for mode in MODES:
        models[mode],report["training"][mode] = train_binding(rows,mode,encoder if mode=="ettin" else None,vocab)
        print(mode,report["training"][mode])
    for arm in ARMS:
        heads[arm],report["training"][arm] = train_transition(arm,bank)
    for split,held in (("known",False),("held",True)):
        report[split] = {}
        for size in (2,4,8,16):
            report[split][size] = evaluate(list(scenarios(size,held=held)),models,heads,encoder,vocab)
            print(split,size,report[split][size]["ettin"]["binding"])
    report["causal"] = causal(models,heads,encoder,vocab)
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
