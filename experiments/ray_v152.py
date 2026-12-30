"""Frozen Nova-15 with a learned template selector, distilled verifier and soft gate."""
from experiments.ray_v15 import (torch,nn,F,np,Path,os,json,hashlib,WEIGHTS,clock,load_base,adapt,
    merge,Corpus,cache,scorer,load_file,save_file,classify,temperatures)
from experiments.ray152_format import train_templates

EXPERTS = ('direct','compat','raw','distilled')


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name] = json.loads(raw) if name.endswith('.json') else np.frombuffer(raw,'<i4')
    info = files['meta.json']
    n,g,c,t = info['splits']
    assert len(info['labels'])==n+g+c and len(info['widths'])==n+g+c+t
    return info,Corpus(files['ids.bin'],info['lengths'])


def indices(info,matrix):
    w = np.array(info['widths'])
    chosen = (np.array(info['attrs'])@matrix).argmax(1)
    valid = (chosen==np.array(info['rules']))&(chosen!=0)
    positions = np.cumsum(w)[:,None]-w[:,None]+np.arange(6)
    pos = np.minimum(positions,w.sum()-1)
    old = np.asarray(info['compat'])[pos]
    new = np.where(valid[:,None],np.asarray(info['rewrite'])[pos],old)
    return old,new,valid


def guard(original,rewritten):
    # A large distribution change is a warning, not a proof of changed meaning.
    return (original.softmax(-1)-rewritten.softmax(-1)).abs().sum(-1)<=.60


def gate():
    return nn.Sequential(nn.Linear(18,24),nn.Tanh(),nn.Linear(24,4))


def route(z,mask,valid,model):
    # Statistics are invariant to a simultaneous permutation of answer columns.
    p = z.softmax(-1)
    top = p.topk(2,dim=-1).values
    entropy = -(p*p.clamp_min(1e-8).log()).sum(-1)
    distance = (p-p.mean(1,keepdim=True)).abs().sum(-1)
    x = torch.cat([top[:,:,0],top[:,:,0]-top[:,:,1],entropy,distance,
                   mask.sum(1,keepdim=True)/6,valid[:,None].float()],1)
    weights = model(x).softmax(-1)
    mix = (weights[:,:,None]*p).sum(1)
    return mix.clamp_min(1e-12).log().masked_fill(~mask,-1e4),weights


def fit_verifier(h,ids,proj,mask,y,teacher,n,kd):
    torch.manual_seed(17)
    model = scorer('compat').to(h.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0006)
    for epoch in range(3):
        for ix in torch.randperm(n,device=h.device).split(256):
            z = classify('compat',h[ids[ix]].flatten(0,1).float(),proj,model).reshape(-1,6)
            z = z.masked_fill(~mask[ix],-1e4)
            loss = F.cross_entropy(z,y[ix])
            if kd:
                loss = .5*loss+.5*F.cross_entropy(z/1.5,teacher[ix])*1.5**2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return model


def fit_gate(z,mask,valid,y):
    torch.manual_seed(17)
    model = gate().to(z.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.005)
    for epoch in range(16):
        for ix in torch.randperm(len(y),device=z.device).split(256):
            logits,weights = route(z[ix],mask[ix],valid[ix],model)
            loss = F.cross_entropy(logits,y[ix])+.01*weights.square().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def all_logits(h,proj,model,ids,mask):
    return torch.cat([classify('compat',h[ix].flatten(0,1).float(),proj,model).reshape(-1,6)
                      for ix in ids.split(512)]).masked_fill(~mask,-1e4)


def fit(info,h,proj,heads,matrix,out):
    dev = h.device
    n,g,c,t = info['splits']
    orig,new,valid = indices(info,matrix)
    old,ids,use,y = [torch.as_tensor(a,device=dev) for a in (orig,new,valid,info['labels'])]
    mask = torch.arange(6,device=dev)[None,:]<torch.tensor(info['widths'],device=dev)[:,None]
    with torch.no_grad():
        direct = classify('direct',h[info['direct']].float(),proj,heads['direct']).masked_fill(~mask,-1e4)
        legacy = all_logits(h,proj,heads['compat'],old,mask)
        scores = dict(direct=direct,compat=legacy,raw=all_logits(h,proj,None,ids,mask),
                      rewritten=all_logits(h,proj,heads['compat'],ids,mask))
        safe = use & guard(legacy,scores['rewritten'])
        ids = torch.where(safe[:,None],ids,old)
        scores['raw'] = all_logits(h,proj,None,ids,mask)
        teacher = ((direct[:n]/1.5).softmax(1)+(legacy[:n]/1.5).softmax(1))/2
    for name in ('hard','distilled'):
        heads[name] = fit_verifier(h,ids,proj,mask,y,teacher,n,name=='distilled')
        save_file(heads[name].state_dict(),out/(name+'.safetensors'))
        scores[name] = all_logits(h,proj,heads[name],ids,mask)
    z = torch.stack([scores[name] for name in EXPERTS],1)
    ix = slice(n,n+g)
    router = fit_gate(z[ix],mask[ix],safe[ix],y[ix])
    save_file(router.state_dict(),out/'router.safetensors')
    with torch.no_grad():
        scores['routed'],weights = route(z,mask,safe,router)
        scores['mean'] = z.softmax(-1).mean(1).clamp_min(1e-12).log().masked_fill(~mask,-1e4)
        cal = slice(n+g,n+g+c)
        temp = {k:temperatures(v[cal],y[cal]) for k,v in scores.items()}
        pred = {k:v[-t:].tolist() for k,v in scores.items()}
        pred.update(weights=weights[-t:].tolist(),converted=valid[-t:].tolist(),safe=safe[-t:].tolist())
        (out/'predictions.json').write_text(json.dumps(pred,allow_nan=False))
    return router,temp


@torch.no_grad()
def timing(net,info,corpus,proj,heads,matrix,router,temp):
    old,new,use = indices(info,matrix)
    times = []
    for i in range(-info['splits'][-1],-info['splits'][-1]+25):
        w = info['widths'][i]
        t0 = clock()
        loc,inv = np.unique([info['direct'][i],*old[i,:w],*new[i,:w]],return_inverse=True)
        x,end = corpus.batch(loc)
        from experiments.ray_v15 import last
        a = last(net,x,end)[inv]
        p = predict(a,proj,heads,w,use[i],router,temp)
        p.cpu()
        times.append(1000*(clock()-t0))
    return np.percentile(times[5:],[50,95]).tolist()


def predict(a,proj,heads,w,use,router,temp):
    original = classify('compat',a[1:w+1],proj,heads['compat']).flatten()
    proposed = classify('compat',a[w+1:],proj,heads['compat']).flatten()
    safe = guard(original,proposed) & bool(use)
    features = torch.where(safe,a[w+1:],a[1:w+1])
    z = torch.stack([classify('direct',a[:1],proj,heads['direct'])[0,:w],
                     original,
                     classify('compat',features,proj).flatten(),
                     classify('compat',features,proj,heads['distilled']).flatten()])
    logits,_ = route(z[None],torch.ones(1,w,device=a.device,dtype=torch.bool),
                     safe.reshape(1),router)
    return (logits[0]/temp['routed']).softmax(0)


def main():
    torch.set_num_threads(5)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    info,corpus = unpack()
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    begin = clock()
    matrix = train_templates()
    (out/'templates.json').write_text(json.dumps(matrix.tolist()))
    _,lm = load_base('base','cuda')
    proj = lm.lm_head.weight[info['ids']].float()
    net = lm.model
    adapt(net)
    parent = load_file('foundation.safetensors')
    assert set(parent)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(parent,strict=False)
    merge(net)
    heads = {}
    for k in ('direct','compat'):
        heads[k] = scorer(k).cuda()
        heads[k].load_state_dict(load_file(k+'.safetensors'))
    h = cache(net,corpus,'joint')
    mark = clock()
    router,temp = fit(info,h,proj,heads,matrix,out)
    trained = clock()
    ms = timing(net,info,corpus,proj,heads,matrix,router,temp)
    size = lambda model:sum(p.numel() for p in model.parameters())
    stats = dict(base=size(lm),heads={k:size(m) for k,m in heads.items()},gate=size(router),
        template_coefficients=matrix.size,fit_s=trained-mark,seconds=clock()-begin,ms=ms,
        temp=temp,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    print(stats,flush=True)
    (out/'training.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
