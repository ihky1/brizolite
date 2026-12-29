"""Transfer with shared-weight iterative readout, no world-model path."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from experiments.ray_v103 import Unified,E5,schedule,evaluate
from experiments.ray11_contrast import squares

ROOT = Path('checkpoints/ray-v11')
import os
OUT = Path(os.environ.get('RAY11_OUTPUT','runs/ray11-model'))


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.step = nn.GRUCell(256,96)
        self.read = nn.Linear(96,1)

    def forward(self,h,base):
        x = self.norm(h).float()
        z = x.new_zeros(len(x),96)
        out = []
        for _ in range(3):
            z = self.step(x,z)
            out.append(base+self.read(z).flatten().float())
        return out


class Transfer(Unified):
    def __init__(self,arm,path=E5):
        super().__init__(path)
        self.load()
        assert arm in ('partial','full')
        self.load_state_dict(load_file('checkpoints/ray-v10.4/control.safetensors'),strict=False)
        del self.state
        self.refine = Refiner()
        self.depth = 3
        e = self.judgment.multi
        e.encoder.layer[-2:].requires_grad_(True)
        if arm=='full':
            e.encoder.requires_grad_(True)
            e.embeddings.requires_grad_(True)
        self.eval()

    def logits(self,ids):
        h = self.embed(ids)
        base = self.tasks.binary(h).flatten().float()
        return [base]+self.refine(h,base)

    @torch.inference_mode()
    def score(self,pairs,task='binary'):
        if task!='binary' or self.depth==0:
            return super().score(pairs,task)
        return [v for i in range(0,len(pairs),64)
                for v in self.logits(self.inputs(pairs[i:i+64]))[self.depth].tolist()]


def restore(arm):
    net = Transfer(arm)
    params = net.trainable()
    seen = set()
    for path in sorted(ROOT.glob(arm+'-*.safetensors')):
        for k,v in load_file(path).items():
            if k.startswith('embedding.'):
                _,start,end = k.split('.')
                key = 'judgment.multi.embeddings.word_embeddings.weight'
                params[key].data[int(start):int(end)] += v.float()
                seen.add(k)
            else:
                params[k].data.copy_(v)
                seen.add(k)
    expected = set(params)
    if arm=='full':
        n = len(params['judgment.multi.embeddings.word_embeddings.weight'])
        expected.remove('judgment.multi.embeddings.word_embeddings.weight')
        expected.update(f'embedding.{i}.{min(i+40000,n)}' for i in range(0,n,40000))
    assert seen==expected
    return net


def save(net,arm,initial):
    weights = {k:p.detach().cpu() for k,p in net.trainable().items()}
    if initial is not None:
        delta = weights.pop('judgment.multi.embeddings.word_embeddings.weight')-initial
        for i in range(0,len(delta),40000):
            b = delta[i:i+40000]
            save_file({f'embedding.{i}.{i+len(b)}':b.half().contiguous()},OUT/f'{arm}-{i}.safetensors')
    save_file(weights,OUT/f'{arm}-layers.safetensors')


def objective(logits,y):
    # Mine high-scoring false answers within each batch, keeping the full BCE.
    b = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    return b.mean()+.25*b.masked_fill(y>=.5,0).topk(max(1,len(b)//8)).values.mean()


def reversal(z):
    z = z.view(-1,2,2)
    return (F.softplus(1-z[:,0,0]+z[:,0,1])+F.softplus(1-z[:,1,1]+z[:,1,0])+
            F.softplus(1-z[:,0,0]+z[:,1,0])+F.softplus(1-z[:,1,1]+z[:,0,1])).mean()/4


def main():
    OUT.mkdir(parents=True)
    torch.set_num_threads(5)
    meta = json.loads(Path('natural.json').read_text())
    replay = json.loads(Path('manifest.json').read_text())
    def data(name,manifest,dtype,width):
        blob = Path(name).read_bytes()
        assert sha256(blob).hexdigest()==manifest['sha256']
        arr = np.frombuffer(blob,dtype).reshape(-1,width)
        return torch.tensor(arr[:,:128],device='cuda',dtype=torch.long),torch.tensor(arr[:,-1],device='cuda',dtype=torch.float32)
    x,y = data('examples.bin',replay,'<i4',130)
    nx,ny = data('natural.bin',meta,'<f4',129)
    rng = np.random.default_rng(17)
    order = schedule(replay['slices'],rng)[:1536]
    rows = json.loads(Path('rows.json').read_text())
    net = Transfer('partial','e5')
    rules = net.tok([q for q,p in rows],padding=True,return_tensors='pt').input_ids.cuda()
    labels = torch.tensor([p for q,p in rows],device='cuda')
    bits = torch.tensor([[float(evaluate(p)>>i&1) for i in range(4)] for _,p in rows],device='cuda')
    pairs = [p for group in squares(16384) for p in group]
    cx = net.inputs(pairs).cuda()
    cy = torch.tensor([1.,0.,0.,1.],device='cuda').repeat(16)
    meta.update(replay=replay['sha256'],squares=sha256(json.dumps(pairs).encode()).hexdigest())
    for arm in ('partial','full'):
        net = Transfer(arm,'e5').cuda().train()
        net.judgment.eval()
        initial = net.judgment.multi.embeddings.word_embeddings.weight.detach().cpu() if arm=='full' else None
        pars = net.trainable()
        opt = torch.optim.AdamW([dict(params=[p for k,p in pars.items() if k.startswith('judgment.')]),
                                 dict(params=[p for k,p in pars.items() if not k.startswith('judgment.')])],fused=True)
        torch.manual_seed(17)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i,(g,idx) in enumerate(order):
            rate = min(1,(i+1)/100)*(1-.9*i/len(order))
            for group,lr in zip(opt.param_groups,(.000009,.00022)):
                group['lr'] = lr*rate
            opt.zero_grad(set_to_none=True)
            ids = torch.as_tensor(idx[:128],device='cuda')
            ci = (torch.randint(16384,(16,1),device='cuda')*4+torch.arange(4,device='cuda')).flatten()
            ni = torch.cat((torch.randint(8192,(16,),device='cuda'),torch.randint(8192,len(nx),(80,),device='cuda')))
            ri = torch.randint(len(rows),(48,),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                task = {1:'binary',4:'ranking',8:'action'}[g]
                logits = net.tasks[task](net.embed(x[ids])).flatten().float()
                loss = F.binary_cross_entropy_with_logits(logits,y[ids])
                if g>1:
                    loss += F.cross_entropy(logits.reshape(-1,g),y[ids].reshape(-1,g).argmax(1))
                s,b = net(rules[ri])
                loss += F.cross_entropy(s.float().flatten(0,1),labels[ri].flatten())
                loss += .5*F.binary_cross_entropy_with_logits(b.float(),bits[ri])
                natural = net.logits(nx[ni])
                square = net.logits(cx[ci])
                for w,n,c in zip((.5,.1,.1,.3),natural,square):
                    loss += w*(objective(n,ny[ni])+.35*(objective(c,cy)+reversal(c)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars.values(),1.)
            opt.step()
            if i%256==0:
                print(arm,i,loss.item(),perf_counter()-start,flush=True)
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        meta[arm] = dict(seconds=perf_counter()-start,steps=len(order),device=torch.cuda.get_device_name(),
            total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in pars.values()),
            refiner=sum(p.numel() for p in net.refine.parameters()),peak=torch.cuda.max_memory_allocated())
        save(net,arm,initial)
        del net,opt,pars,initial
    (OUT/'training.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
