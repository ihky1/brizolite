"""Frozen Single features. Factorial ablation of distillation and set interaction."""
from experiments.ray_v14 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,clock,
    load_base,adapt,head,pool,save_file,extract,restore)
from torch import nn
from experiments.ray142_teacher import teach


class Comparison(nn.Module):
    def __init__(self,interaction):
        super().__init__()
        self.interaction = interaction
        self.project = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU())
        self.readout = nn.Sequential(nn.Linear(384,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,h,prior,mask):
        x = self.project(h)
        if self.interaction:
            center = (x*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
            other = center.expand_as(x)
        else:
            other = x
        correction = self.readout(torch.cat([x,other,x*other],-1)).squeeze(-1)
        return (prior+correction).masked_fill(~mask,-1e4)


def group(h,z,widths):
    sizes = torch.tensor(widths,device=h.device)
    pos = torch.arange(max(widths),device=h.device)
    mask = pos[None,:]<sizes[:,None]
    idx = (sizes.cumsum(0)-sizes)[:,None]+pos
    idx = idx.masked_fill(~mask,0)
    return h[idx],z[idx],mask


def objective(z,gold,soft,kd):
    hard = F.cross_entropy(z,gold)
    if not kd:
        return hard
    return .5*hard+.5*F.cross_entropy(z,soft)


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name.split('.')[0]] = (json.loads(raw) if name.endswith('.json') else
                                     np.frombuffer(raw,'<i4').reshape(-1,LIMIT))
    return files


@torch.no_grad()
def embed(net,clf,a,widths):
    h = extract(net,a)
    return group(h,clf(h).flatten(),widths)


@torch.no_grad()
def benchmark(net,clf,module,a,widths):
    times = []
    offset = 0
    for w in widths[:25]:
        rows = a[offset:offset+w]
        offset+=w
        start = clock()
        lens = (rows!=-1).sum(1)
        x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
        h = pool(net,x,torch.tensor(lens-1,device='cuda'),'lora')
        z = clf(h).view(1,w)
        if module is not None:
            z = module(h.unsqueeze(0),z,torch.ones_like(z,dtype=torch.bool))
        z.softmax(1).cpu()
        times.append(1000*(clock()-start))
    return np.percentile(times[5:],[50,95]).tolist()


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    data = unpack()
    info = data['meta']
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    start = clock()
    probs = teach(data['teach'],out)
    torch.cuda.empty_cache()
    _,lm = load_base('base','cuda')
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()),
                teacher_correct=sum(int(np.argmax(p))==y for p,y in zip(probs,info['gold'])))
    net = lm.model
    adapt(net)
    clf = head(net,'lora').cuda()
    preds = {}
    widths = info['test_width']
    for name,path,k in [('combined','combined','visible'),('single','parent','test')]:
        params = restore(net,clf,path+'.safetensors')
        test = embed(net,clf,data[k],widths)
        preds[name] = test[1][test[2]].tolist()
        meta[name] = dict(ms=benchmark(net,clf,None,data[k],widths))
    meta['adapter'] = sum(v.numel() for v in params.values())
    begin = clock()
    train = embed(net,clf,data['train'],info['train_width'])
    meta['cache_s'] = clock()-begin
    print('Features ready',clock()-start,flush=True)
    y = torch.tensor(info['gold'],device='cuda')
    soft = torch.zeros_like(train[1])
    soft[train[2]] = torch.tensor([v for p in probs for v in p],device='cuda')
    rng = np.random.default_rng(17)
    batches = [b for epoch in range(5) for b in np.array_split(rng.permutation(len(y)),35)]
    for name,kd,mix in [('hard',False,False),('soft',True,False),('set',False,True),('distilled',True,True)]:
        torch.manual_seed(17)
        model = Comparison(mix).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
        begin = clock()
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            z = model(*(v[idx] for v in train))
            loss = objective(z,y[idx],soft[idx],kd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        assert torch.isfinite(loss)
        meta[name] = dict(seconds=clock()-begin,trainable=sum(v.numel() for v in model.parameters()),
                          steps=len(batches),ms=benchmark(net,clf,model,data['test'],widths))
        save_file(model.state_dict(),out/(name+'.safetensors'))
        with torch.no_grad():
            preds[name] = model(*test)[test[2]].tolist()
        print(name,meta[name],flush=True)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
