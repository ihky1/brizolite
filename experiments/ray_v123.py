"""One Qwen pass with optional four-action Prism simulation."""
from experiments.ray_v121 import (torch, nn, F, np, Path, os, json, hashlib, WEIGHTS,
    LIMIT, clock, load_base, adapt, head, pool, batches, timing, load_file, save_file)


class Simulator(nn.Module):
    def __init__(self,width=1024):
        super().__init__()
        self.plan = nn.Sequential(nn.Linear(width,256),nn.GELU(),nn.Linear(256,4*64))
        self.decode = nn.Linear(64,width)
        self.feedback = nn.Sequential(nn.Linear(4*64,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,h):
        plan = self.plan(h)
        future = h[:,None]+self.decode(plan.reshape(-1,4,64))
        return future,self.feedback(plan)


class Decision(nn.Module):
    def __init__(self,clf,sim):
        super().__init__()
        self.clf,self.sim = clf,sim

    def forward(self,h):
        z = self.clf(h)
        if self.sim is not None:
            _,feedback = self.sim(h)
            z = z+feedback
        return z


def causal_loss(h,y,clf,sim):
    states = h.reshape(-1,5,h.size(-1))
    pred,_ = sim(states[:,0])
    target = states[:,1:].detach()
    costs = (pred[:,:,None]-target[:,None]).square().mean(-1)
    align = costs.diagonal(dim1=1,dim2=2).mean()
    swap = F.cross_entropy(-20*costs.reshape(-1,4),torch.arange(4,device=h.device).repeat(len(states)))
    z = clf(pred).squeeze(-1)
    gold = y.reshape(-1,5)
    same = gold[:,1:]==gold[:,:1]
    anchor = clf(states[:,0]).detach().sigmoid()
    stable = ((z.sigmoid()-anchor).square()*same).mean()
    return F.binary_cross_entropy_with_logits(z,gold[:,1:])+.2*align+.15*swap+.5*stable


@torch.no_grad()
def score(net,clf,sim,data,out,name):
    decision = Decision(clf,sim)
    direct,full = {},{}
    for k,arr in data.items():
        h = torch.empty(len(arr),1024,device='cuda')
        for ids,pos,idx in batches(arr):
            h[idx] = pool(net,ids,pos,'lora')
        direct[k] = clf(h).flatten().tolist()
        full[k] = decision(h).flatten().tolist()
        if k=='causal' and sim is not None:
            future,_ = sim(h[::5])
            target = h.reshape(-1,5,1024)[:,1:]
            cost = (future[:,:,None]-target[:,None]).square().mean(-1)
            diag = dict(forecast=clf(future).squeeze(-1).tolist(),
                        correct=cost.diagonal(dim1=1,dim2=2).mean().item(),
                        wrong=(cost.sum()-cost.diagonal(dim1=1,dim2=2).sum()).item()/(len(target)*12),
                        copy=(target-h[::5,None]).square().mean().item())
            (out/'forecast.json').write_text(json.dumps(diag,allow_nan=False))
    if sim is not None:
        (out/'disabled.json').write_text(json.dumps(direct,allow_nan=False))
    (out/f'{name}.json').write_text(json.dumps(full,allow_nan=False))
    return timing(net,decision,'lora',data['transfer'])


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    _,lm = load_base('base','cuda')
    start = clock()
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()))
    net = lm.model
    adapt(net)
    clf = head(net,'lora').cuda()
    adapters = {k:v for k,v in net.named_parameters() if v.requires_grad}
    params = {**{'net.'+k:v for k,v in adapters.items()},**{'head.'+k:v for k,v in clf.named_parameters()}}
    data = {}
    manifest = json.loads(Path('manifest.json').read_text())
    for k,item in manifest.items():
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['tokens_sha256']
        data[k] = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    rng = np.random.default_rng(17)
    order = []
    train = {}
    for k,size,block in [('train',80,5),('replay',64,1)]:
        a = data.pop(k)
        raw = Path(k+'.y').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest[k]['labels_sha256']
        lengths = (a!=-1).sum(1)
        idx = np.arange(len(a)).reshape(-1,block)
        rng.shuffle(idx)
        if k=='replay':
            idx = idx[np.argsort(lengths[idx[:,0]])]
        for i in idx.reshape(-1,size):
            order.append((k,i,int(lengths[i].max())))
        train[k] = (torch.tensor(a.clip(min=0),device='cuda',dtype=torch.long),
                    torch.tensor(lengths-1,device='cuda'),torch.tensor(list(raw),device='cuda',dtype=torch.float32))
    rng.shuffle(order)
    for name in ('ray122','prism122','parent','control','joint'):
        torch.manual_seed(17)
        state = load_file((name if name.endswith('122') else 'parent')+'.safetensors')
        assert state.keys()==params.keys()
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(state[k])
            if name=='parent':
                soft = torch.empty(len(train['replay'][2]),device='cuda')
                for k,idx,n in order:
                    if k=='replay':
                        x,pos,_ = train[k]
                        soft[idx] = clf(pool(net,x[idx,:n],pos[idx],'lora')).flatten().sigmoid()
        sim = Simulator().cuda() if name=='joint' else None
        info = {}
        if name in ('control','joint'):
            groups = [dict(params=clf.parameters()),dict(params=list(adapters.values()))]
            if sim is not None:
                groups.append(dict(params=sim.parameters()))
            opt = torch.optim.AdamW(groups,fused=True)
            weights = [p for g in opt.param_groups for p in g['params']]
            begin = clock()
            for step,(k,idx,n) in enumerate(order):
                for g,lr in zip(opt.param_groups,(.00015,.00005,.001)):
                    g['lr'] = lr*min(1,(step+1)/50)*(1-.9*step/len(order))
                opt.zero_grad(set_to_none=True)
                x,pos,y = train[k]
                h = pool(net,x[idx,:n],pos[idx],'lora')
                z = clf(h)
                target = y[idx] if k=='train' else .5*y[idx]+.5*soft[idx]
                if sim is not None:
                    _,feedback = sim(h)
                    z = z+feedback
                loss = F.binary_cross_entropy_with_logits(z.flatten(),target)
                if k=='train' and sim is not None:
                    loss = loss+.5*causal_loss(h,target,clf,sim)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(weights,1.)
                opt.step()
                if step%320==0:
                    print(name,step,loss.item(),clock()-begin,flush=True)
            assert torch.isfinite(loss)
            info.update(seconds=clock()-begin,steps=len(order),trainable=sum(p.numel() for p in weights))
            save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
            if sim is not None:
                save_file(sim.state_dict(),out/'simulator.safetensors')
                meta['disabled'] = dict(ms=timing(net,clf,'lora',data['transfer']))
        info['ms'] = score(net,clf,sim,data,out,name)
        meta[name] = info
        meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
        (out/'training.json').write_text(json.dumps(meta,indent=2))
        print(name,info,flush=True)


if __name__=='__main__':
    main()
