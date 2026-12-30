"""One text-only route decision before a frozen Qwen pass."""
from experiments.ray_v152 import (torch,nn,F,np,Path,os,json,hashlib,WEIGHTS,clock,load_base,adapt,
    merge,Corpus,cache,scorer,load_file,save_file,classify,temperatures,gate,route,guard,
    all_logits,predict)
from experiments.ray_v15 import last
from experiments.ray153_features import fidelity,lessons

ROUTES = ('direct','compat','rewritten')


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name] = json.loads(raw) if name.endswith('.json') else np.frombuffer(raw,'<f4' if name.endswith('f32') else '<i4')
    info = files['meta.json']
    n,c,t = info['splits']
    assert len(info['labels'])==n+c and len(info['widths'])==n+c+t
    x = torch.tensor(files['features.f32'].reshape(n+c+t,146))
    checks = torch.tensor(files['checks.f32'].reshape(sum(info['widths']),12))
    return info,Corpus(files['ids.bin'],info['lengths']),x,checks


def checker():
    return nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1))


def selector():
    return nn.Sequential(nn.Linear(147,48),nn.Tanh(),nn.Linear(48,3))


def train_checker():
    torch.manual_seed(17)
    model = checker()
    opt = torch.optim.AdamW(model.parameters(),lr=.025)
    def data(held):
        rows = lessons(held)
        return torch.tensor([fidelity(q,a,s) for q,a,s,y in rows],dtype=torch.float32),torch.tensor([float(y) for *_,y in rows])
    x,y = data(False)
    for step in range(160):
        loss = F.binary_cross_entropy_with_logits(model(x).flatten(),y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    h,t = data(True)
    with torch.no_grad():
        p = model(h).flatten().sigmoid()
        return model.eval(),dict(train=len(x),test=len(t),correct=int(((p>=.5)==t.bool()).sum()),
                                 false_accept=int(((p>=.5)&~t.bool()).sum()),false_reject=int(((p<.5)&t.bool()).sum()))


def available(logits,allowed):
    blocked = (~allowed).unsqueeze(1)&(torch.arange(3,device=logits.device)==2)
    return logits.masked_fill(blocked,-1e4)


def fit_selector(x,allowed,z,y):
    # Learn per-route success, with a small log-loss tie break and no benchmark IDs.
    torch.manual_seed(17)
    model = selector()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.03)
    hits = (z.argmax(2)==y[:,None]).float()
    correct_mass = z.softmax(2).gather(2,y[:,None,None].expand(-1,3,1)).squeeze(2)
    reward = .85*hits+.15*correct_mass
    valid = torch.stack([torch.ones_like(allowed),torch.ones_like(allowed),allowed],1)
    for _ in range(12):
        for ix in torch.randperm(len(x)).split(256):
            loss = F.binary_cross_entropy_with_logits(model(x[ix]),reward[ix],reduction='none')
            loss = loss[valid[ix]].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def decide(x,checks,k,semantic,router):
    score = float(semantic(checks).sigmoid().min()) if k else 0.
    allowed = torch.tensor([bool(k) and score>=.5])
    values = router(torch.cat([x,torch.tensor([score])])[None])
    return int(available(values,allowed).argmax())


@torch.no_grad()
def experts(info,h,proj,heads,oldgate):
    w = np.array(info['widths'])
    pos = np.cumsum(w)[:,None]-w[:,None]+np.arange(6)
    mask = torch.tensor(np.arange(6)<w[:,None],device=h.device)
    use = torch.tensor(np.array(info['rules'])>0,device=h.device)
    loc = np.minimum(pos,w.sum()-1)
    old,new = [torch.tensor(np.asarray(info[k])[loc],device=h.device) for k in ('compat','rewrite')]
    a = classify('direct',h[info['direct']].float(),proj,heads['direct']).masked_fill(~mask,-1e4)
    b = all_logits(h,proj,heads['compat'],old,mask)
    c = all_logits(h,proj,heads['compat'],new,mask)
    safe = use & guard(b,c)
    ids = torch.where(safe[:,None],new,old)
    z = torch.stack([a,b,all_logits(h,proj,None,ids,mask),all_logits(h,proj,heads['distilled'],ids,mask)],1)
    prev,_ = route(z,mask,safe,oldgate)
    return torch.stack([a,b,c],1).cpu(),prev.cpu()


def train(info,x,checks,z,prev,out):
    n,c,t = info['splits']
    w = np.array(info['widths'])
    y = torch.tensor(info['labels'])
    semantic,diag = train_checker()
    save_file(semantic.state_dict(),out/'fidelity.safetensors')
    with torch.no_grad():
        proposed = torch.tensor(np.asarray(info['rules'])>0)
        conf = torch.tensor(np.minimum.reduceat(semantic(checks).sigmoid().flatten().numpy(),np.cumsum(w)-w))
        conf[~proposed] = 0.
        allowed = proposed & (conf>=.5)
        features = torch.cat([x,conf[:,None]],1)
    router = fit_selector(features[:n],allowed[:n],z[:n],y[:n])
    save_file(router.state_dict(),out/'selector.safetensors')
    with torch.no_grad():
        idx = torch.arange(len(w))
        selected = available(router(features),allowed).argmax(1)
        routes = dict(routed=selected,structural=proposed.long()*2,filtered=allowed.long()*2)
        logits = {k:z[idx,v] for k,v in routes.items()}
        logits.update({k:z[:,i] for i,k in enumerate(ROUTES)},nova152=prev)
        temp = {k:temperatures(v[n:n+c],y[n:n+c]) for k,v in logits.items()}
        pred = {k:v[-t:].tolist() for k,v in logits.items()}
        pred.update(selected=selected[-t:].tolist(),proposed=proposed[-t:].tolist(),allowed=allowed[-t:].tolist())
        (out/'predictions.json').write_text(json.dumps(pred,allow_nan=False))
    return semantic,router,temp,diag


@torch.no_grad()
def benchmark(net,info,corpus,proj,heads,oldgate,x,checks,semantic,router,temp):
    widths = np.array(info['widths'])
    starts = np.cumsum(widths)-widths
    n = sum(info['splits'][:2])
    records = {k:[] for k in ('nova152','routed')}
    for step in range(85):
        i = n+(step%4)*80+step//4
        w = widths[i]
        sl = slice(starts[i],starts[i]+w)
        for k in list(records)[::1 if step%2==0 else -1]:
            begin = clock()
            if k=='routed':
                r = decide(x[i],checks[sl],info['rules'][i],semantic,router)
                ids = [info['direct'][i]] if r==0 else info['compat' if r==1 else 'rewrite'][sl]
                tokens,end = corpus.batch(np.asarray(ids))
                mode = 'direct' if r==0 else 'compat'
                p = classify(mode,last(net,tokens,end),proj,heads[mode]).flatten()[:w]
                p = (p/temp[k]).softmax(0)
            else:
                ids,inv = np.unique([info['direct'][i],*info['compat'][sl],*info['rewrite'][sl]],return_inverse=True)
                tokens,end = corpus.batch(ids)
                p = predict(last(net,tokens,end)[inv],proj,heads,w,info['rules'][i],oldgate,{'routed':1.})
            p.cpu()
            records[k].append(1000*(clock()-begin))
    return {k:np.percentile(v[5:],[50,95]).tolist() for k,v in records.items()}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    info,corpus,x,checks = unpack()
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    begin = clock()
    _,lm = load_base('base','cuda')
    proj = lm.lm_head.weight[info['ids']].float()
    net = lm.model
    adapt(net)
    parent = load_file('foundation.safetensors')
    assert set(parent)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(parent,strict=False)
    merge(net)
    heads = {}
    for k in ('direct','compat','distilled'):
        heads[k] = scorer('direct' if k=='direct' else 'compat').cuda()
        heads[k].load_state_dict(load_file(k+'.safetensors'))
    oldgate = gate().cuda()
    oldgate.load_state_dict(load_file('router.safetensors'))
    h = cache(net,corpus,'routes')
    z,prev = experts(info,h,proj,heads,oldgate)
    mark = clock()
    semantic,router,temp,diag = train(info,x,checks,z,prev,out)
    trained = clock()
    ms = benchmark(net,info,corpus,proj,heads,oldgate,x,checks,semantic,router,temp)
    size = lambda model:sum(p.numel() for p in model.parameters())
    stats = dict(base=size(lm),checker=size(semantic),router=size(router),check=diag,fit_s=trained-mark,
                 seconds=clock()-begin,ms=ms,temp=temp,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    print(stats,flush=True)
    (out/'training.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
