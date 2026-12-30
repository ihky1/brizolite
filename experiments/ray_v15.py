"""One shared LoRA backbone, direct letter choice and independent statement verification."""
from experiments.ray_v144 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,clock,
    load_base,adapt,save_file,load_file,last,features,aligned)
from experiments.ray142_teacher import teach
from torch import nn
import gc


class Corpus:
    def __init__(self,values,lengths):
        self.ids = values
        self.lengths = np.asarray(lengths,dtype=np.int64)
        self.starts = np.cumsum(self.lengths)-self.lengths
        assert self.lengths.min()>0 and self.lengths.sum()==len(values)

    def batch(self,idx,device='cuda'):
        n = self.lengths[idx]
        offsets = np.arange(n.max())
        loc = self.starts[idx,None]+np.minimum(offsets,n[:,None]-1)
        return torch.as_tensor(self.ids[loc],device=device,dtype=torch.long),torch.as_tensor(n-1,device=device)


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name.split('.')[0]] = json.loads(raw) if name.endswith('.json') else np.frombuffer(raw,'<i4')
    info = files['meta']
    for k in ('direct','compat'):
        files[k] = Corpus(files[k],info['lengths'][k])
    assert len(files['direct'].lengths)==sum(info['splits'])
    assert len(files['compat'].lengths)==sum(info['widths'])
    files["baseline"] = np.fromfile("baseline.bin",dtype="<i4").reshape(1280,320)
    return files


def merge(net):
    # Fold Q/V updates once for the frozen feature pass and inference.
    with torch.no_grad():
        for layer in net.layers:
            for name in ('q_proj','v_proj'):
                a = getattr(layer.self_attn,name)
                m = a.linear
                m.weight.copy_(m.weight.float()+2*(a.up.weight@a.down.weight))
                setattr(layer.self_attn,name,m)


def scorer(mode):
    last_layer = nn.Linear(128,1 if mode=='compat' else 6)
    nn.init.zeros_(last_layer.weight)
    nn.init.zeros_(last_layer.bias)
    return nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),last_layer)


def prior(mode,h,proj):
    return h@proj[:6].T if mode=='direct' else (h@(proj[6]-proj[7]))[:,None]


def classify(mode,h,proj,model=None):
    z = prior(mode,h,proj)
    if model is not None:
        z = z+model(h)
    return z


def decision_loss(z,target,weights,verify):
    loss = F.cross_entropy(z,target,reduction='none')
    if verify:
        loss = .5*loss+.5*F.binary_cross_entropy_with_logits(z,target,reduction='none').mean(1)
    return (weights*loss).mean()


def batches(widths,lengths,seed,size):
    rng = np.random.default_rng(seed)
    plan = []
    for w in sorted(set(widths)):
        idx = np.flatnonzero(widths==w)
        idx = idx[np.argsort(lengths[idx]+rng.random(len(idx))*15)]
        for i in range(0,len(idx),size):
            plan.append((w,idx[i:i+size]))
    rng.shuffle(plan)
    return plan


def row_ids(mode,idx,w,start):
    if mode=='direct':
        return idx
    return (start[idx,None]+np.arange(w)).flatten()


def fit_adapter(net,proj,files,widths,start,target,weights,out):
    params = {k:p for k,p in net.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(),lr=.00003,fused=True)
    n = len(files['teach'])
    plan = batches(widths[:n],files['direct'].lengths[:n],17,24)
    begin = clock()
    for step,(w,idx) in enumerate(plan):
        opt.param_groups[0]['lr'] = .00003*min(1,(step+1)/35)*(1-.9*step/len(plan))
        opt.zero_grad(set_to_none=True)
        for mode in ('direct','compat'):
            x,end = files[mode].batch(row_ids(mode,idx,w,start))
            h = last(net,x,end)
            z = classify(mode,h,proj)[:,:w].reshape(len(idx),w)
            loss = decision_loss(z,target[idx,:w],weights[idx],mode=='compat')
            (.5*loss).backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.)
        opt.step()
        if step%100==0:
            print('LoRA',step,len(plan),clock()-begin,flush=True)
    assert torch.isfinite(loss)
    save_file({k:v.detach() for k,v in params.items()},out/'foundation.safetensors')
    return dict(trainable=sum(v.numel() for v in params.values()),steps=len(plan),seconds=clock()-begin)


@torch.no_grad()
def cache(net,corpus,mode):
    n = len(corpus.lengths)
    h = torch.empty(n,1024,device='cuda',dtype=torch.bfloat16)
    order = np.argsort(corpus.lengths)
    begin = clock()
    for i in range(0,n,192):
        idx = order[i:i+192]
        x,end = corpus.batch(idx)
        h[idx] = last(net,x,end).bfloat16()
        if i%48000==0:
            print(mode,'cache',i,n,clock()-begin,flush=True)
    return h


def temperatures(z,y):
    # Independent calibration. Fixed grid chosen before evaluation.
    grid = torch.exp(torch.linspace(-2,2,161,device=z.device))
    costs = F.cross_entropy((z[None]/grid[:,None,None]).flatten(0,1),y.repeat(len(grid)),
                            reduction='none').view(len(grid),-1).mean(1)
    return float(grid[costs.argmin()])


def fit_head(mode,h,proj,info,widths,start,target,weights,out):
    torch.manual_seed(17)
    model = scorer(mode).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
    n,ncal,ntest = info['splits']
    begin = clock()
    steps = 0
    for epoch in range(3):
        plan = batches(widths[:n],np.zeros(n),epoch+17,512)
        for w,idx in plan:
            opt.zero_grad(set_to_none=True)
            x = h[row_ids(mode,idx,w,start)].float()
            z = classify(mode,x,proj,model)[:,:w].reshape(len(idx),w)
            loss = decision_loss(z,target[idx,:w],weights[idx],mode=='compat')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            steps+=1
        assert torch.isfinite(loss)
    meta = dict(trainable=sum(p.numel() for p in model.parameters()),steps=steps,seconds=clock()-begin)
    save_file(model.state_dict(),out/(mode+'.safetensors'))
    with torch.no_grad():
        result = {}
        for variant,module in [('initial',None),('final',model)]:
            z = torch.full((ncal+ntest,6),-1e4,device='cuda')
            for w in sorted(set(widths[n:])):
                ix = np.flatnonzero(widths[n:]==w)+n
                x = h[row_ids(mode,ix,w,start)].float()
                z[ix-n,:w] = classify(mode,x,proj,module)[:,:w].reshape(len(ix),w)
            y = torch.tensor(info['labels'][n:],device='cuda')
            temp = temperatures(z[:ncal],y)
            meta[variant+'_T'] = temp
            result[variant] = z[ncal:].tolist()
    return model,meta,result


@torch.no_grad()
def benchmark(net,model,mode,corpus,proj,widths,start,n):
    times = []
    for i in range(n,n+25):
        w = widths[i]
        t = clock()
        x,end = corpus.batch(row_ids(mode,np.array([i]),w,start))
        classify(mode,last(net,x,end),proj,model)[:,:w].reshape(w).softmax(0).cpu()
        times.append(1000*(clock()-t))
    return np.percentile(times[5:],[50,95]).tolist()


def main():
    torch.set_num_threads(5)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    files = unpack()
    info = files['meta']
    n,ncal,ntest = info['splits']
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    start_time = clock()
    teacher = teach(files['teach'],out)
    gc.collect()
    torch.cuda.empty_cache()
    _,lm = load_base('base','cuda')
    net = lm.model
    proj = lm.lm_head.weight[info['ids']].float()
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()),
        teacher_correct=sum(int(np.argmax(p))==y for p,y in zip(teacher,info['labels'])))
    widths = np.array(info['widths'])
    start = np.cumsum(widths)-widths
    adapt(net)
    state = load_file('parent.safetensors')
    assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state,strict=False)
    preds = {}
    with torch.no_grad():
        h = features(net,files['baseline'])
        z = (h@proj[:6].T).view(-1,2,2,6)
        sizes = torch.tensor(widths[n+ncal:n+ncal+len(z)],device='cuda')
        a,b = aligned(z[:,0],sizes)
        c,d = aligned(z[:,1],sizes)
        preds['parent'] = ((a+b)/2-.25*(c+d)).tolist()
    y = torch.tensor(info['labels'][:n],device='cuda')
    target = F.one_hot(y,6).float()
    target[:len(teacher)] = .5*target[:len(teacher)]+.5*torch.tensor([p+[0.]*(6-len(p)) for p in teacher],device='cuda')
    weights = torch.tensor(info['weights'],device='cuda')
    meta['adapter'] = fit_adapter(net,proj,files,widths,start,target,weights,out)
    merge(net)
    for mode in ('direct','compat'):
        begin = clock()
        h = cache(net,files[mode],mode)
        elapsed = clock()-begin
        model,stats,preds[mode] = fit_head(mode,h,proj,info,widths,start,target,weights,out)
        stats['cache_s'] = elapsed
        stats['ms'] = benchmark(net,model,mode,files[mode],proj,widths,start,n+ncal)
        meta[mode] = stats
        del h
        print(mode,stats,clock()-start_time,flush=True)
    meta.update(seconds=clock()-start_time,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
