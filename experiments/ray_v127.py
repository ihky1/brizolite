"""Semantic consistency and polarity separation with matched replay."""
from experiments.ray_v126 import (torch,nn,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,
    clock,load_base,adapt,head,pool,load_file,save_file,extract,Router,fit)
from experiments.ray_v121 import timing


def objective(logits,y,extra):
    loss = F.binary_cross_entropy_with_logits(logits,y)
    if not extra:
        return loss
    z = logits.view(-1,4)
    prob = z.sigmoid().view(-1,2,2)
    consistent = (prob[:,:,0]-prob[:,:,1]).square().mean()
    gaps = z[:,:2,None]-z[:,None,2:]
    sign = y[::4,None,None]*2-1
    return loss+.6*consistent+.25*F.softplus(1-sign*gaps).mean()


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
    def labels(k):
        raw = Path(k+'.y').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest[k]['labels_sha256']
        return torch.tensor(list(raw),device='cuda',dtype=torch.float32)

    blind = data['blind']
    preds = {}
    router = Router()
    router.head[-1] = nn.Linear(64,2)
    router.cuda()
    known = np.concatenate([data['paired'][::4],data['replay'][::4]])
    samples = torch.tensor(np.concatenate([known,data['proxy']]),device='cuda',dtype=torch.long)
    tasks = (torch.arange(len(samples),device='cuda')>=len(known)).long()
    meta['detector'] = fit(router,samples,tasks,6,.01)
    save_file(router.state_dict(),out/'detector.safetensors')
    with torch.no_grad():
        preds['unknown'] = router(torch.tensor(blind,device='cuda',dtype=torch.long)).softmax(1)[:,1].tolist()
    order = []
    train = {}
    for k,size in [('paired',4),('replay',1)]:
        a = data[k]
        lengths = (a!=-1).sum(1)
        x = torch.tensor(a.clip(min=0),device='cuda',dtype=torch.long)
        train[k] = (x,torch.tensor(lengths-1,device='cuda'),labels(k))
        ids = np.arange(len(a)).reshape(-1,size)
        rng.shuffle(ids)
        for i in ids.reshape(-1,32):
            order.append((k,i,int(lengths[i].max())))
    rng.shuffle(order)
    for name,parent in [('parent','supervised'),('bce','supervised'),('invariant','supervised'),
                        ('without_prism','control'),('with_prism','joint')]:
        torch.manual_seed(17)
        state = load_file(parent+'.safetensors')
        assert state.keys()==params.keys()
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(state[n])
        info = {}
        if name!='parent':
            opt = torch.optim.AdamW([dict(params=adapters.values()),dict(params=clf.parameters())],fused=True)
            begin = clock()
            for step,(k,idx,n) in enumerate(order):
                for g,lr in zip(opt.param_groups,(.000035,.00015)):
                    g['lr'] = lr*min(1,(step+1)/20)*(1-.9*step/len(order))
                opt.zero_grad(set_to_none=True)
                x,pos,y = train[k]
                logits = clf(pool(net,x[idx,:n],pos[idx],'lora')).flatten()
                loss = objective(logits,y[idx],k=='paired' and name!='bce')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                opt.step()
            assert torch.isfinite(loss)
            info.update(seconds=clock()-begin,steps=len(order),trainable=sum(v.numel() for v in params.values()))
            save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
        with torch.no_grad():
            preds[name] = clf(extract(net,blind)).flatten().sigmoid().tolist()
            info['ms'] = timing(net,clf,'lora',blind)
        meta[name] = info
        print(name,info,clock()-start,flush=True)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
