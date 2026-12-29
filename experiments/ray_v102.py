"""Matched mono and dual decision models. Core routes are loaded only on demand."""
from pathlib import Path
import gc
import json
from hashlib import sha256
from time import perf_counter
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
from safetensors.torch import load_file,save_file
from experiments.ray_v101 import E5,CKPT as PARENT,split as replay_split
from experiments.ray_v10 import Universal,encode
from experiments.ray102_data import family,build,JUDGE,FITS
from experiments.ray102_teacher import generate

OUT = Path('runs/ray102-model')
CKPT = Path('checkpoints/ray-v10.2')
ARMS = ('e5','dual')


def probability(p):
    return p[:,0]+.5*(p[:,2]+p[:,3])


class Decision(nn.Module):
    def __init__(self,arm='e5',path=E5):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.multi = AutoModel.from_pretrained(path,local_files_only=True).requires_grad_(False)
        self.multi.encoder.layer[-2:].requires_grad_(True)
        self.core = Universal().load().requires_grad_(False) if arm=='dual' else None
        torch.manual_seed(17)
        self.head = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,4))
        self.temps = {}

    def params(self):
        return {k:v for k,v in self.named_parameters() if v.requires_grad}

    def load(self):
        state = load_file(CKPT/f'{self.arm}-17.safetensors')
        assert state.keys()==self.params().keys()
        self.load_state_dict(state,strict=False)
        self.temps = json.loads((CKPT/'training.json').read_text())[self.arm]['temps']
        return self.eval()

    def inputs(self,rows):
        device = next(self.parameters()).device
        text = [f'query: {c} Question: {q} Context: {d}' for c,q,d,*_ in rows]
        ids = self.tok(text,padding=True,truncation=True,max_length=512,return_tensors='pt').input_ids.to(device)
        if self.core is None:
            return ids,torch.zeros(len(rows),256,device=device)
        x = encode(self.core.tok,[r[1]+' '+r[2] for r in rows],[r[0] for r in rows])
        with torch.no_grad():
            return ids,self.core.embed(torch.from_numpy(x).long().to(device))

    def forward(self,ids,core):
        mask = ids.ne(self.tok.pad_token_id)
        h = self.multi(input_ids=ids,attention_mask=mask).last_hidden_state
        pooled = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        return self.head(torch.cat([h[:,0],pooled,core],1)).float()

    @torch.inference_mode()
    def distribution(self,rows):
        result = []
        for i in range(0,len(rows),32):
            batch = rows[i:i+32]
            logits = self(*self.inputs(batch))
            temps = logits.new_tensor([self.temps.get(family(r[0]),1.) for r in batch])
            result.append((logits/temps[:,None]).softmax(1).cpu())
        return torch.cat(result)

    def rate(self,rows):
        return probability(self.distribution(rows)).tolist()

    def judge(self,question,situation='',criterion=JUDGE):
        p = self.distribution([(criterion,question,situation)])
        return dict(score=probability(p).item(),**dict(zip(('yes','no','missing','uncertain'),p[0].tolist())))


def temperatures(logits,y,rows):
    grid = torch.linspace(.4,4,73)
    temps = {}
    for key in sorted({family(r[0]) for r in rows}):
        idx = [i for i,r in enumerate(rows) if family(r[0])==key]
        scores = (logits[idx,None,:]/grid[None,:,None]).log_softmax(2)
        loss = -(scores*y[idx,None,:]).sum(2).mean(0)
        temps[key] = float(grid[loss.argmin()])
    return temps


def run(arm,parts,natural,replay):
    net = Decision(arm,'e5')
    parent = load_file(PARENT/'judgment-17.safetensors')
    net.load_state_dict({k:v for k,v in parent.items() if k.startswith('multi.')},strict=False)
    net.cuda().eval()
    torch.manual_seed(17)
    start = perf_counter()
    # Cache frozen Core once per row. Both arms see identical input order.
    sets = [parts['train'],natural['train'],replay]
    def prepare(data):
        chunks = [net.inputs(data[i:i+128]) for i in range(0,len(data),128)]
        width = max(v.size(1) for v,_ in chunks)
        x = torch.cat([F.pad(v,(0,width-v.size(1)),value=net.tok.pad_token_id) for v,_ in chunks])
        return x,torch.cat([v for _,v in chunks]),torch.tensor([r[3] for r in data],device='cuda'),x.ne(net.tok.pad_token_id).sum(1).cpu()
    cache = [prepare(rows) for rows in sets]
    torch.cuda.synchronize()
    prep = perf_counter()-start
    opt = torch.optim.AdamW([dict(params=net.head.parameters(),lr=.00045),
                             dict(params=net.multi.encoder.layer[-2:].parameters(),lr=.000015)],fused=True)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    net.multi.train()
    net.head.train()
    for epoch in range(2):
        order = torch.randperm(len(sets[0])//8)
        for group in order.split(10):
            opt.zero_grad(set_to_none=True)
            indices = [(group[:,None]*8+torch.arange(8)).flatten(),torch.randint(len(sets[1]),(32,)),
                       torch.randint(len(sets[2]),(16,))]
            for k,(idx,(x,core,y,lengths)) in enumerate(zip(indices,cache)):
                width = int(lengths[idx].max())
                idx = idx.cuda()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    logits = net(x[idx,:width],core[idx])
                loss = F.cross_entropy(logits,y[idx])*(.35,1.,.25)[k]
                if k==0:
                    scores = probability(logits.softmax(1)).reshape(-1,8)
                    loss += .2*F.relu(.5-scores[:,0:6:2]+scores[:,1:6:2]).mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.params().values(),1.)
            opt.step()
        print(arm,epoch,perf_counter()-start,flush=True)
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    stats = dict(seconds=perf_counter()-start,prep=prep,total=sum(p.numel() for p in net.parameters()),
                 trainable=sum(p.numel() for p in net.params().values()),peak=torch.cuda.max_memory_allocated())
    net.eval()
    def infer(rows):
        with torch.no_grad():
            return torch.cat([net(*net.inputs(rows[i:i+64])).cpu() for i in range(0,len(rows),64)])
    cal = [r for r in parts['cal'][:2048] if r[0]!=JUDGE]+natural['cal']
    # Numerical calibration uses families. Natural advice has its own distribution.
    y = torch.tensor([r[3] for r in cal])
    stats['temps'] = net.temps = temperatures(infer(cal),y,cal)
    for name,rows in [('held',parts['test']),('teacher',natural['test'])]:
        raw = infer(rows)
        target = torch.tensor([r[3] for r in rows])
        p = (raw/torch.tensor([net.temps[family(r[0])] for r in rows])[:,None]).softmax(1)
        result = dict(n=len(rows),accuracy=float((p.argmax(1)==target.argmax(1)).float().mean()),
                      mse=float((probability(p)-probability(target)).square().mean()),
                      raw_mse=float((probability(raw.softmax(1))-probability(target)).square().mean()))
        if name=='held':
            z = probability(p).reshape(-1,8)
            result['paired'] = ((z[:,0:6:2]>.6)&(z[:,1:6:2]<.4)).float().mean(0).tolist()
            result['uncertainty'] = float((p.argmax(1).reshape(-1,8)[:,6:]==torch.tensor([2,3])).float().mean())
        stats[name] = result
    save_file({k:v.detach() for k,v in net.params().items()},OUT/f'{arm}-17.safetensors')
    return stats


def main():
    OUT.mkdir(parents=True)
    torch.manual_seed(102)
    torch.set_num_threads(5)
    start = perf_counter()
    rows = generate()
    report = dict(teacher_seconds=perf_counter()-start,device=torch.cuda.get_device_name(),ratings=len(rows))
    gc.collect()
    torch.cuda.empty_cache()
    parts,real = build(rows)
    original = json.loads(Path('natural.json').read_text())
    replay = [(c,q,d,[float(y),float(1-y),0.,0.]) for c,q,d,y,k in original if replay_split([c,q,d,y,k])>=2]
    keys = sorted({sha256(r[1].casefold().strip().encode()).hexdigest() for r in rows+original})
    (OUT/'question-hashes.json').write_text(json.dumps(keys))
    report.update(questions=len(rows)//4,replay=len(replay),sources=json.loads(Path('sources.json').read_text()),
                  sha256=sha256(json.dumps([parts,real,replay]).encode()).hexdigest(),
                  paired={k:len(v) for k,v in parts.items()},natural={k:len(v) for k,v in real.items()})
    print(report,flush=True)
    for arm in ARMS:
        report[arm] = run(arm,parts,real,replay)
        gc.collect()
        torch.cuda.empty_cache()
    (OUT/'training.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
