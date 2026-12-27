"""One shared, shuffled trajectory curriculum. Compare latent prediction and classification."""
import json
from pathlib import Path
import torch
from torch.nn.functional import normalize
from safetensors.torch import load_file

from brizolite.nano import Nano
from brizolite.v3 import NanoV3
from experiments.jepa.order_model import embed
from experiments.prism_data import evaluation
from experiments.prism03_data import STATES, state_text, command, tables
from experiments.prism05_data import (TRAIN, OPS, SIZES, TRAIN_WORLDS, NEW_WORLDS,
                                      LENGTHS, programs, examples, interventions, trace, render)
from experiments.vprism import batches, evaluate
from experiments.vprism03 import BASE, TOTAL, predict_latent
from experiments.vprism04 import ARMS, fit, replay_cache, make_head

OUT = Path("runs/vprism05")
ROOT = Path("checkpoints/prism-v0.5")


def corpus(model,device):
    tok = model.tokenizer
    left, right, steps, offsets = [], [], [], []
    op_id = {op:i for i,op in enumerate(OPS)}
    for length in range(1,5):
        offsets.append(len(steps))
        steps.extend([[op_id[a] for a in p]+[len(OPS)]*(4-length) for p in programs(length)])
    for w in TRAIN_WORLDS:
        left.extend(tok([state_text(w,STATES[s]) for s in TRAIN],add_special_tokens=False).input_ids)
        commands = {op:" "+command(w,op) for op in OPS}
        for length in range(1,5):
            texts = ["".join(commands[a] for a in p) for p in programs(length)]
            right.extend(tok(texts,add_special_tokens=False).input_ids)
    left = [[tok.cls_token_id]+ids for ids in left]
    right = [ids+[tok.sep_token_id] for ids in right]
    width = max(map(len,left))+max(map(len,right))
    assert width <= 128 and TOTAL == len(TRAIN_WORLDS)*len(TRAIN)*256
    def tensor(x):
        return torch.tensor(x,device=device)
    def padded(rows):
        return tensor([r+[tok.pad_token_id]*(width-len(r)) for r in rows])
    prefix, suffix = padded(left), padded(right)
    size, steps = tensor(list(map(len,left))), tensor(steps)
    sizes, offsets = tensor(SIZES), tensor(offsets)
    pos = torch.arange(width,device=device)[None]
    state_ids = tensor(TRAIN)
    # An extra operation is an identity used only to pad short paths.
    values = tensor(STATES)
    lookup = (tensor([row+[s] for s,row in zip(STATES,tables("stock"))]) * tensor([512,64,8,1])).sum(-1)
    def gather(idx):
        w, s, h = idx//(2048*256), (idx//256)%2048, (idx//64)%4
        program = offsets[h]+(s*64+idx%64)%sizes[h]
        offset = pos - size[idx//256,None]
        tail = suffix[(w*sum(SIZES)+program)[:,None],offset.clamp_min(0)]
        ids = torch.where(offset < 0,prefix[idx//256],tail)
        state = state_ids[s]
        for op in steps[program].unbind(1):
            state = lookup[state,op]
        return ids,(ids!=tok.pad_token_id).long(),values[state]
    return gather


def load(arm, root=ROOT, device="cpu"):
    model = NanoV3("joint",".ettin").restore(root/f"{arm}-17.safetensors").to(device)
    weights = load_file(root/f"{arm}-head.safetensors")
    bank = weights.pop("bank").to(device) if arm=="jepa" else None
    head = make_head(arm).eval()
    head.load_state_dict(weights)
    return model,head.to(device),bank


@torch.no_grad()
def predict(bundle,rows):
    model,head,bank = bundle
    output = []
    for i in range(0,len(rows),128):
        texts = [render(*row) for row in rows[i:i+128]]
        batch = model.tokenizer(texts,padding=True,return_tensors="pt").to(next(head.parameters()).device)
        if batch.input_ids.shape[1]>128:
            raise ValueError("context overflow")
        z = predict_latent(model,head,batch.input_ids,batch.attention_mask)
        output.append((z if bank is None else z @ bank.T).argmax(-1))
    return torch.cat(output).cpu()


def scores(pred,target,initial):
    exact = (pred==target).all(1)
    active = (initial!=target).any(1)
    return dict(exact=exact.float().mean().item(),changed=exact[active].float().mean().item(),
                slot=(pred==target).float().mean().item(),copy=(~active).float().mean().item())


def trajectories(bundle,worlds,length):
    rows = [r for w in worlds for r in examples(w,length)]
    initial = torch.tensor([s for _,s,_ in rows])
    truth = torch.tensor([trace(s,p) for _,s,p in rows])
    direct = predict(bundle,rows)
    state = initial
    path = []
    for t in range(length):
        state = predict(bundle,[(w,tuple(x),(p[t],)) for (w,_,p),x in zip(rows,state.tolist())])
        path.append(state)
    return dict(count=len(rows),direct=scores(direct,truth[:,-1],initial),
                rollout=scores(state,truth[:,-1],initial),
                path=(torch.stack(path,1)==truth).flatten(1).all(1).float().mean().item())


def causal_scores(pred,target,slots):
    idx = torch.arange(len(slots))
    a,b = (x[idx,:,slots] for x in (pred,target))
    real,guess = b[:,0]!=b[:,1], a[:,0]!=a[:,1]
    return dict(count=len(slots),effect=(real==guess).float().mean().item(),
                sensitivity=guess[real].float().mean().item(),
                specificity=(~guess[~real]).float().mean().item(),
                downstream=(a==b).all(1).float().mean().item(),
                exact=(pred==target).flatten(1).all(1).float().mean().item())


def causal(bundle,worlds,length):
    cases = [r for w in worlds for r in interventions(w,length)]
    rows = [(w,s,p) for w,s,a,b,_ in cases for p in (a,b)]
    target = torch.tensor([trace(s,p)[-1] for _,s,p in rows]).view(-1,2,4)
    slots = torch.tensor([dst for *_,dst in cases])
    return causal_scores(predict(bundle,rows).view(-1,2,4),target,slots)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = NanoV3("joint",".ettin").restore(BASE).cuda()
    gather = corpus(model,"cuda")
    vectors = embed(Nano(".ettin").cuda().eval(), [f"Value: {i}." for i in range(8)])
    bank = normalize(vectors-vectors.mean(0))
    torch.manual_seed(17)
    order = torch.randperm(TOTAL,device="cuda")
    replay = replay_cache(model)
    prior = {k:batches(model,v,64) for k,v in evaluation()}
    report = dict(gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),
                  ray=evaluate(model,prior))
    for arm in ARMS:
        stats = fit(model,arm,gather,order,bank,replay,output=OUT)
        stats["retention"] = evaluate(model,prior)
        bundle = load(arm,OUT,"cuda")
        for name, worlds in (("known",TRAIN_WORLDS),("new",NEW_WORLDS)):
            stats[name] = dict(paths={n:trajectories(bundle,worlds,n) for n in LENGTHS},
                               causal={n:causal(bundle,worlds,n) for n in (2,3,4)})
            print(arm,name,stats[name]["paths"][4],stats[name]["causal"][4])
        report[arm] = stats
    (OUT/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
