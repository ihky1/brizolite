"""One frozen E5 for every route. No Ettin weights at inference."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from experiments.ray_v102 import Decision,E5
from experiments.ray_v10 import Universal,transitions,Dynamics
from experiments.ray_v97 import evaluate

OUT = Path('runs/ray103-model')
CKPT = Path('checkpoints/ray-v10.3')


class Unified(Universal):
    def __init__(self,path=E5):
        nn.Module.__init__(self)
        self.judgment = Decision('e5',path).load().requires_grad_(False)
        self.tok = self.judgment.tok
        h = self.judgment.multi.config.hidden_size
        torch.manual_seed(17)
        self.adapt = nn.Sequential(nn.LayerNorm(h),nn.Linear(h,192),nn.GELU())
        self.mix = nn.TransformerEncoderLayer(192,4,384,.1,batch_first=True,norm_first=True)
        self.shared = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,256),nn.GELU())
        self.tasks = nn.ModuleDict({k:nn.Linear(256,1) for k in ('binary','ranking','action')})
        self.state = nn.Linear(256,1024)
        self.heads = nn.ModuleDict(dict(slots=nn.Linear(192,11),out=nn.Linear(192,11),
                                       queries=nn.Linear(192,4),bit=nn.Linear(192,1)))

    def load(self):
        w = load_file(CKPT/'unified-17.safetensors')
        assert w.keys()==self.trainable().keys()
        self.load_state_dict(w,strict=False)
        return self.eval()

    def features(self,ids):
        mask = ids.ne(self.tok.pad_token_id)
        h = self.judgment.multi(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.mix(self.adapt(h),src_key_padding_mask=~mask),mask

    def embed(self,ids):
        h,m = self.features(ids)
        return self.shared(torch.cat([h[:,0],(h*m[...,None]).sum(1)/m.sum(1,keepdim=True)],1))

    def forward(self,ids):
        z,m = self.features(ids)
        scores = torch.cat([self.heads.slots(z),self.heads.queries(z)],-1)
        w = scores.float().masked_fill(~m[...,None],-1e9).softmax(1)
        slots = w.transpose(1,2)@z
        return self.heads.out(slots[:,:11]),self.heads.bit(slots[:,11:]).squeeze(-1)

    def inputs(self,pairs):
        docs,qs = zip(*pairs)
        return self.tok(list(qs),list(docs),truncation=True,max_length=128,padding=True,
                        return_tensors='pt').input_ids.to(next(self.parameters()).device)

    @torch.inference_mode()
    def score(self,pairs,task='binary'):
        scores = []
        for i in range(0,len(pairs),64):
            x = self.inputs(pairs[i:i+64])
            scores.extend(self.tasks[task](self.embed(x)).flatten().tolist())
        return scores

    def judge(self,*args,**kwargs):
        return self.judgment.judge(*args,**kwargs)

    @torch.inference_mode()
    def categorize(self,queries,criteria):
        if not criteria:
            raise ValueError('Provide category descriptions')
        def pool(texts):
            batch = self.tok(texts,padding=True,truncation=True,max_length=512,
                             return_tensors='pt').to(next(self.parameters()).device)
            h = self.judgment.multi(**batch).last_hidden_state
            return F.normalize((h*batch.attention_mask[...,None]).sum(1),dim=-1)
        p = pool(['passage: '+v for v in criteria.values()])
        q = pool(['query: '+v for v in queries])
        return [list(criteria)[i] for i in (q@p.T).argmax(1).tolist()]


@torch.no_grad()
def alignment(net,n,held=False):
    doc,q,s,a = zip(*transitions(n,held))
    x = net.inputs(list(zip(doc,q)))
    w = load_file('checkpoints/prism-v0.7/jepa.safetensors')
    model = Dynamics('jepa',w['bank'])
    model.load_state_dict(w)
    model.to(x.device).eval()
    raw,_ = model(torch.tensor(s,device=x.device),torch.tensor(a,device=x.device)[:,None])
    return x,raw[:,0],model.bank


def schedule(slices,rng):
    order = []
    offset = 0
    for lo,hi,n,g in slices:
        idx = offset+(rng.permutation(n//g)[:,None]*g+np.arange(g)).flatten()
        order.extend((g,idx[i:i+256]) for i in range(0,n,256))
        offset += n
    rng.shuffle(order)
    return order


def main():
    OUT.mkdir(parents=True)
    torch.set_num_threads(5)
    net = Unified('e5').cuda().train()
    net.judgment.eval()
    manifest = json.loads(Path('manifest.json').read_text())
    blob = Path('examples.bin').read_bytes()
    assert sha256(blob).hexdigest()==manifest['sha256']
    data = np.frombuffer(blob,'<i4').reshape(-1,130)
    x = torch.tensor(data[:,:128],device='cuda')
    y = torch.tensor(data[:,-1],dtype=torch.float32,device='cuda')
    rows = json.loads(Path('rows.json').read_text())
    rules = net.tok([q for q,p in rows],padding=True,return_tensors='pt').input_ids.cuda()
    labels = torch.tensor([p for q,p in rows],device='cuda')
    bits = torch.tensor([[float(evaluate(p)>>i&1) for i in range(4)] for _,p in rows],device='cuda')
    px,target,bank = alignment(net,16384)
    rng = np.random.default_rng(17)
    order = schedule(manifest['slices'],rng)+schedule(manifest['slices'],rng)
    opt = torch.optim.AdamW(net.trainable().values(),fused=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    for i,(g,idx) in enumerate(order):
        opt.param_groups[0]['lr'] = .00055*min(1,(i+1)/150)*(1-.9*i/len(order))
        opt.zero_grad(set_to_none=True)
        ids = torch.as_tensor(idx,device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            task = {1:'binary',4:'ranking',8:'action'}[g]
            logits = net.tasks[task](net.embed(x[ids])).flatten().float()
            loss = F.binary_cross_entropy_with_logits(logits,y[ids])
            if g>1:
                loss += F.cross_entropy(logits.reshape(-1,g),y[ids].reshape(-1,g).argmax(1))
            ri = torch.randint(len(rows),(80,),device='cuda')
            s,b = net(rules[ri])
            loss += F.cross_entropy(s.float().flatten(0,1),labels[ri].flatten())
            loss += .5*F.binary_cross_entropy_with_logits(b.float(),bits[ri])
            if i%2==0:
                pi = torch.randint(len(px),(32,),device='cuda')
                z = net.state(net.embed(px[pi])).view(-1,4,256).float()
                loss += .5*(1-F.cosine_similarity(z,target[pi],dim=-1)).mean()
                loss += .25*F.cross_entropy((10*z@bank.T).float().flatten(0,1),(target[pi]@bank.T).argmax(-1).flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.trainable().values(),1.)
        opt.step()
        if i%500==0:
            print(i,loss.item(),perf_counter()-start,flush=True)
    torch.cuda.synchronize()
    assert torch.isfinite(loss)
    manifest.update(seconds=perf_counter()-start,steps=len(order),device=torch.cuda.get_device_name(),
                    total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in net.trainable().values()),
                    peak=torch.cuda.max_memory_allocated())
    save_file({k:p.detach() for k,p in net.trainable().items()},OUT/'unified-17.safetensors')
    (OUT/'training.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
