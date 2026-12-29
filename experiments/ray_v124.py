"""Language gate and autoregressive latent transitions."""
from experiments.ray_v123 import (torch, nn, F, np, Path, os, json, hashlib, WEIGHTS,
    LIMIT, clock, load_base, adapt, head, pool, batches, timing, load_file, save_file, Simulator)


class Adaptive(nn.Module):
    def __init__(self,clf,sim,gate,mode):
        super().__init__()
        self.clf,self.sim,self.gate,self.mode = clf,sim,gate,mode

    def forward(self,h):
        z = self.clf(h)
        if self.mode=='off':
            return z
        if self.mode=='on':
            return z+self.sim(h)[1]
        g = self.gate(h).sigmoid()
        if self.training:
            return z+g*self.sim(h)[1]
        # Only evaluate the simulation branch for selected rows.
        idx = torch.where(g.flatten()>=.5)[0]
        if len(idx):
            z[idx] += self.sim(h[idx])[1]
        return z


def rollout(sim,h,actions):
    rows = torch.arange(len(h),device=h.device)
    states = []
    for a in actions.T:
        h = sim(h)[0][rows,a]
        states.append(h)
    return torch.stack(states,1)


def action_tensor(name):
    return torch.tensor(list(Path(name+'.actions').read_bytes()),device='cuda').view(-1,5)


@torch.no_grad()
def evaluate(net,clf,sim,gate,data,out,modes):
    results = {name:{} for name in modes}
    for key,a in data.items():
        h = torch.empty(len(a),1024,device='cuda')
        for ids,pos,idx in batches(a):
            h[idx] = pool(net,ids,pos,'lora')
        for name,mode in modes.items():
            decision = Adaptive(clf,sim,gate,mode).eval()
            results[name][key] = decision(h).flatten().tolist()
            if key=='probe' and mode!='off':
                seq = rollout(sim,h[::11],action_tensor('probe'))
                results[name]['rollout'] = clf(seq).flatten().tolist()
                if mode=='adaptive':
                    results[name]['gate'] = gate(h).sigmoid().flatten().tolist()
                    results[name]['wrong'] = clf(rollout(sim,h[::11],(action_tensor('probe')+1)%4)).flatten().tolist()
    times = {}
    for name,mode in modes.items():
        (out/f'{name}.json').write_text(json.dumps(results[name],allow_nan=False))
        times[name] = timing(net,Adaptive(clf,sim,gate,mode).eval(),'lora',data['probe'].reshape(-1,11,LIMIT)[:,6:].reshape(-1,LIMIT))
    return times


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
    for k,size,block in [('train',44,11),('replay',64,1),('teacher',64,4)]:
        a = data.pop(k)
        raw = Path(k+'.y').read_bytes()
        if k!='teacher':
            assert hashlib.sha256(raw).hexdigest()==manifest[k]['labels_sha256']
        if k=='train':
            labels = np.frombuffer(raw,'u1').reshape(-1,6)
            y = np.concatenate([labels,labels[:,1:]],1).flatten()
        elif k=='teacher':
            y = .65*np.tile([1,0,0,1],len(a)//4)+.35*np.frombuffer(raw,'<f4')
        else:
            y = list(raw)
        lengths = (a!=-1).sum(1)
        idx = np.arange(len(a)).reshape(-1,block)
        rng.shuffle(idx)
        if k=='replay':
            idx = idx[np.argsort(lengths[idx[:,0]])]
        for i in idx.reshape(-1,size):
            order.append((k,i,int(lengths[i].max())))
        train[k] = (torch.tensor(a.clip(min=0),device='cuda',dtype=torch.long),
                    torch.tensor(lengths-1,device='cuda'),torch.tensor(y,device='cuda',dtype=torch.float32))
    rng.shuffle(order)
    sim = Simulator().cuda()
    sim.load_state_dict(load_file('simulator.safetensors'))
    gate = nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,1)).cuda()
    meta['ms'] = {}
    for name in ('control','joint'):
        state = load_file(name+'.safetensors')
        assert state.keys()==params.keys()
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(state[k])
        meta['ms'].update(evaluate(net,clf,sim,gate,data,out,{name:'on' if name=='joint' else 'off'}))
        print(name,meta['ms'][name],clock()-start,flush=True)
    model = Adaptive(clf,sim,gate,'adaptive').train()
    net.eval()
    acts = action_tensor('train')
    opt = torch.optim.AdamW([dict(params=m) for m in (clf.parameters(),adapters.values(),sim.parameters(),gate.parameters())],fused=True)
    weights = [p for g in opt.param_groups for p in g['params']]
    begin = clock()
    for step,(k,idx,n) in enumerate(order):
        for g,lr in zip(opt.param_groups,(.0001,.00004,.00035,.0004)):
            g['lr'] = lr*min(1,(step+1)/100)*(1-.9*step/len(order))
        opt.zero_grad(set_to_none=True)
        x,pos,y = train[k]
        h = pool(net,x[idx,:n],pos[idx],'lora')
        target = y[idx]
        z = model(h).flatten()
        loss = F.binary_cross_entropy_with_logits(z,target)
        with torch.no_grad():
            base = clf(h).flatten()
            assisted = base+sim(h)[1].flatten()
            improve = (assisted.sigmoid()-target).abs()<(base.sigmoid()-target).abs()
        loss = loss+.1*F.binary_cross_entropy_with_logits(gate(h.detach()).flatten(),improve.float())
        if k=='train':
            states = h.view(-1,11,1024)
            seq = rollout(sim,states[:,0],acts[idx[::11]//11])
            forecast = clf(seq).squeeze(-1)
            loss = loss+.4*F.binary_cross_entropy_with_logits(forecast,target.view(-1,11)[:,1:6])
            loss = loss+.1*F.smooth_l1_loss(seq,states[:,1:6].detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights,1.)
        opt.step()
        if step%500==0:
            print(step,loss.item(),clock()-begin,flush=True)
    assert torch.isfinite(loss)
    meta.update(train_seconds=clock()-begin,steps=len(order),trainable=sum(p.numel() for p in weights))
    save_file({k:v.detach() for k,v in params.items()},out/'adaptive.safetensors')
    save_file(sim.state_dict(),out/'future.safetensors')
    save_file(gate.state_dict(),out/'gate.safetensors')
    meta['ms'].update(evaluate(net,clf,sim,gate,data,out,dict(disabled='off',forced='on',adaptive='adaptive')))
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
