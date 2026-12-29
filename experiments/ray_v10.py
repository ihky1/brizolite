"""Core universal candidate scores, structured rules and Prism state alignment."""
from pathlib import Path
from random import Random
from time import perf_counter
from hashlib import sha256
import json
import gc
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from experiments.ray_v97 import Scaled
from experiments.ray_v98 import restore
from experiments.ray8_data import encode
from experiments.prism07_data import command,sample_action,POOL,FRESH
from experiments.prism07_model import Dynamics
from experiments.ray10_teacher import teach,MODEL,REV

OUT = Path('runs/ray10-model')
CKPT = Path('checkpoints/ray-v10')


class Universal(Scaled):
    def __init__(self):
        super().__init__('68m_base',17)
        h = self.base.config.hidden_size
        self.shared = nn.Sequential(nn.LayerNorm(2*h),nn.Linear(2*h,256),nn.GELU())
        self.tasks = nn.ModuleDict({k:nn.Linear(256,1) for k in ('binary','ranking','action')})
        self.state = nn.Linear(256,4*256)

    def load(self,parent=False):
        weights = load_file('checkpoints/ray-v9.8/core-17.safetensors' if parent else CKPT/'core-17.safetensors')
        expected = {k for k in self.trainable() if not parent or k.startswith(('base.','heads.'))}
        assert weights.keys()==expected
        self.load_state_dict(weights,strict=False)
        return self.eval()

    def embed(self,x):
        mask = x.ne(self.tok.pad_token_id)
        h = self.base(input_ids=x,attention_mask=mask).last_hidden_state
        avg = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        return self.shared(torch.cat([h[:,0],avg],1))

    @torch.inference_mode()
    def score(self,pairs,task='binary'):
        if not pairs:
            return []
        docs,qs = zip(*pairs)
        ids = torch.from_numpy(encode(self.tok,list(docs),list(qs))).long()
        return [v for x in ids.split(64) for v in self.tasks[task](
            self.embed(x.to(next(self.parameters()).device))).flatten().tolist()]

    def choose(self,text,question,options,task='binary'):
        if not options or any(not o.strip() for o in options):
            raise ValueError('Provide nonempty candidate strings')
        scores = self.score([(text,question+' '+o) for o in options],task)
        return dict(index=int(np.argmax(scores)),logits=scores)


def transitions(n,held=False):
    rng = Random(101 if held else 100)
    for _ in range(n):
        names = rng.sample(FRESH if held else POOL,4)
        s = [rng.randrange(8) for _ in names]
        a = sample_action(rng,4)
        yield ' '.join(f'{name}={v}' for name,v in zip(names,s)),command(rng,names,a,held).text,s,a


@torch.no_grad()
def alignment(tok,n,device,held=False):
    doc,q,s,a = zip(*transitions(n,held))
    w = load_file('checkpoints/prism-v0.7/jepa.safetensors')
    model = Dynamics('jepa',w['bank'])
    model.load_state_dict(w)
    model.to(device).eval()
    raw,_ = model(torch.tensor(s,device=device),torch.tensor(a,device=device)[:,None])
    return torch.tensor(encode(tok,list(doc),list(q)),device=device,dtype=torch.long),raw[:,0],model.bank


def batches():
    rng = np.random.default_rng(10)
    result = []
    for lo,hi,k,g in [(0,640000,'binary',1),(640000,1040000,'ranking',4),
                      (1040000,1880000,'binary',1),(1880000,2000000,'action',8)]:
        order = (lo+rng.permutation((hi-lo)//g)[:,None]*g+np.arange(g)).flatten()
        result.extend((k,g,order[i:i+256]) for i in range(0,len(order),256))
    rng.shuffle(result)
    return result


def train():
    OUT.mkdir(parents=True)
    torch.manual_seed(17)
    torch.set_num_threads(5)
    manifest = json.loads(Path('manifest.json').read_text())
    blob = Path('train.bin').read_bytes()
    assert sha256(blob).hexdigest()==manifest['sha256']
    data = np.frombuffer(blob,'<u2').reshape(2000000,114)
    net = Universal().load(parent=True)
    start = perf_counter()
    soft = teach(data,net.tok)
    (OUT/'teacher.json').write_text(json.dumps(dict(model=MODEL,revision=REV,soft=soft)))
    manifest.update(teacher_seconds=perf_counter()-start,teacher_correct=sum(int((v>=.5)==data[i,-1]) for i,v in soft.items()))
    print('Teacher',manifest['teacher_correct'],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    net.cuda().train()
    x = torch.tensor(data[:,:112].astype('int32'),device='cuda')
    y = torch.tensor(data[:,-1].astype('float32'),device='cuda')
    ix = list(soft)
    y[ix] = .7*y[ix]+.3*torch.tensor(list(soft.values()),device='cuda')
    rows = json.loads(Path('rows.json').read_text())
    rules = net.tok([q for q,p in rows],padding=True,return_tensors='pt').input_ids.cuda()
    labels = torch.tensor([p for q,p in rows],device='cuda')
    px,target,bank = alignment(net.tok,16384,'cuda')
    groups = [[],[],[]]
    for k,p in net.trainable().items():
        groups[0 if k.startswith('base.') else 1 if k.startswith('heads.') else 2].append(p)
    opt = torch.optim.AdamW([dict(params=g) for g in groups],fused=True)
    schedule = batches()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,(task,g,idx) in enumerate(schedule):
        for group,lr in zip(opt.param_groups,(1e-5,1e-4,6e-4)):
            group['lr'] = lr*min(1,(i+1)/200)*(1-.9*i/len(schedule))
        opt.zero_grad(set_to_none=True)
        ids = torch.as_tensor(idx,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = net.tasks[task](net.embed(x[ids])).flatten().float()
            loss = F.binary_cross_entropy_with_logits(logits,y[ids])
            if g>1:
                loss += F.cross_entropy(logits.view(-1,g),y[ids].view(-1,g).argmax(1))
            if i%2==0:
                ri = torch.randint(len(rows),(48,),device='cuda')
                s,b = net(rules[ri])
                loss += .6*F.cross_entropy(s.float().flatten(0,1),labels[ri].flatten())
                pi = torch.randint(len(px),(32,),device='cuda')
                z = net.state(net.embed(px[pi])).view(-1,4,256).float()
                loss += .5*(1-F.cosine_similarity(z,target[pi],dim=-1)).mean()
                loss += .25*F.cross_entropy((10*z@bank.T).flatten(0,1),(target[pi]@bank.T).argmax(-1).flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
        if i%1000==0:
            print(i,loss.item(),perf_counter()-start,flush=True)
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    manifest.update(seconds=perf_counter()-start,device=torch.cuda.get_device_name(),steps=len(schedule),
        total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.trainable().values()),
        peak=torch.cuda.max_memory_allocated())
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/'core-17.safetensors')
    (OUT/'training.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    train()
