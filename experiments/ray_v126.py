"""Blind token routing and decoder-independent mixtures of specialist outputs."""
from experiments.ray_v125 import (torch,nn,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,
    clock,load_base,adapt,head,pool,load_file,save_file,Simulator,Adaptive,extract)

TASKS = ('bank','boolq','rte','science','general')


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Embedding(8193,32,padding_idx=0)
        self.head = nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,5))

    def forward(self,ids):
        valid = ids>=0
        h = self.lookup((ids.remainder(8192)+1)*valid)
        def aggregate(n):
            return h[:,:n].sum(1)/valid[:,:n].sum(1,keepdim=True).clamp(min=1).sqrt()
        return self.head(torch.cat([aggregate(44),aggregate(LIMIT)],1))


def language_head():
    return nn.Sequential(nn.Linear(1024,128),nn.GELU(),nn.Linear(128,3))


def combine(route,pred):
    weights,idx = route.topk(2,dim=1)
    votes = pred.gather(1,idx)
    hard = votes[:,0]
    mix = (votes*weights).sum(1)/weights.sum(1)
    uncertain = (weights[:,0]<.85)|((hard-.5).abs()<.15)
    return dict(hard=hard,mix=mix,confidence=torch.where(uncertain,mix,hard),extra=uncertain)


def fit(model,x,y,epochs,lr):
    start = clock()
    opt = torch.optim.AdamW(model.parameters(),lr=lr)
    for _ in range(epochs):
        for i in torch.randperm(len(x),device='cuda').split(128):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[i]),y[i])
            loss.backward()
            opt.step()
    assert torch.isfinite(loss)
    model.eval()
    return dict(seconds=clock()-start,trainable=sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def benchmark(router,net,clf,generic,select,blind):
    times = {}
    for mode in ('hard','mix','confidence','distilled'):
        lat = []
        calls = 0
        if mode=='distilled':
            select('distilled')
        for i,row in enumerate(blind[:55]):
            start = clock()
            ids = torch.tensor(row[None,:],device='cuda',dtype=torch.long)
            n = int((row!=-1).sum())
            pos = torch.tensor([n-1],device='cuda')
            if mode=='distilled':
                clf(pool(net,ids[:,:n],pos,'lora')).sigmoid()
            else:
                w,idx = router(ids).softmax(1).topk(2,dim=1)
                first,second = idx[0].tolist()
                def run(j):
                    select(TASKS[j])
                    return (generic if j==4 else clf)(pool(net,ids[:,:n],pos,'lora')).sigmoid()
                p = run(first)
                if mode=='mix' or (mode=='confidence' and (w[0,0]<.85 or abs(p.item()-.5)<.15)):
                    p = (p*w[0,0]+run(second)*w[0,1])/w.sum()
                    calls += int(i>=5)
            lat.append((clock()-start)*1000)
        times[mode] = dict(ms=np.percentile(lat[5:],[50,95]).tolist(),extra=calls)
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
    parent = load_file('adaptive.safetensors')
    assert parent.keys()==params.keys()
    sim = Simulator().cuda()
    sim.load_state_dict(load_file('future.safetensors'))
    gate = nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,1)).cuda()
    gate.load_state_dict(load_file('gate.safetensors'))
    generic = Adaptive(clf,sim,gate,'adaptive').eval()
    states = {k:load_file(k+'.safetensors',device='cuda') for k in TASKS[:4]}
    states['general'] = {k:v.cuda() for k,v in parent.items()}
    active = None
    @torch.no_grad()
    def select(k):
        nonlocal active
        if active==k:
            return
        assert states[k].keys()==params.keys()
        for name,p in params.items():
            p.copy_(states[k][name])
        active = k

    def labels(k):
        raw = Path(k+'.y').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest[k]['labels_sha256']
        return torch.tensor(list(raw),device='cuda')

    a = np.concatenate([data[t] for t in TASKS])
    x = torch.tensor(a,device='cuda',dtype=torch.long)
    y = torch.cat([labels(t) for t in TASKS]).float()
    tasks = torch.cat([torch.full((len(data[t]),),i,device='cuda') for i,t in enumerate(TASKS)])
    router = Router().cuda()
    meta['router'] = fit(router,x,tasks,7,.01)
    save_file(router.state_dict(),out/'router.safetensors')
    blind = data['blind']
    predictions = {}
    teachers = []
    with torch.no_grad():
        routes = router(torch.tensor(blind,device='cuda',dtype=torch.long)).softmax(1)
        for t in TASKS:
            select(t)
            decoder = generic if t=='general' else clf
            teachers.append(decoder(extract(net,data[t])).flatten())
            predictions[t] = decoder(extract(net,blind)).flatten().sigmoid()
            print(t,clock()-start,flush=True)
        predictions['routes'] = routes
        predictions.update(combine(routes,torch.stack([predictions[t] for t in TASKS],1)))
    teacher = torch.cat(teachers)
    language = language_head().cuda()
    begin = clock()
    h = extract(net,data['edits'])
    meta['language'] = fit(language,h,labels('edits'),14,.002)
    meta['language']['including_features'] = clock()-begin
    save_file(language.state_dict(),out/'language.safetensors')
    with torch.no_grad():
        predictions['language'] = language(extract(net,data['language'])).softmax(1)
    lengths = (a!=-1).sum(1)
    pos = torch.tensor(lengths-1,device='cuda')
    order = [idx for _ in range(2) for idx in rng.permutation(len(a)).reshape(-1,32)]
    for name in ('supervised','distilled'):
        active = None
        select('general')
        active = None
        opt = torch.optim.AdamW([dict(params=adapters.values(),lr=.000055),dict(params=clf.parameters(),lr=.0003)],fused=True)
        begin = clock()
        for step,idx in enumerate(order):
            opt.zero_grad(set_to_none=True)
            z = clf(pool(net,x[idx,:lengths[idx].max()].clamp_min(0),pos[idx],'lora')).flatten()
            loss = F.binary_cross_entropy_with_logits(z,y[idx])
            if name=='distilled':
                loss = .6*loss+1.6*F.binary_cross_entropy_with_logits(z/2,(teacher[idx]/2).sigmoid())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
            if step%400==0:
                print(name,step,loss.item(),clock()-begin,flush=True)
        assert torch.isfinite(loss)
        meta[name] = dict(steps=len(order),seconds=clock()-begin,trainable=sum(p.numel() for p in params.values()))
        states[name] = {k:p.detach().clone() for k,p in params.items()}
        save_file(states[name],out/f'{name}.safetensors')
        with torch.no_grad():
            predictions[name] = clf(extract(net,blind)).flatten().sigmoid()
    meta['latency'] = benchmark(router,net,clf,generic,select,blind)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps({k:v.tolist() for k,v in predictions.items()},allow_nan=False))


if __name__=='__main__':
    main()
