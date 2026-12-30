"""One shared scorer. Matched independent vs relative supervision."""
from experiments.ray_v127 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,
    clock,load_base,adapt,head,pool,load_file,save_file,extract,timing)


def objective(z,y,relative):
    if z.shape[1]==1:
        return F.binary_cross_entropy_with_logits(z.flatten(),y.float())
    independent = F.binary_cross_entropy_with_logits(z,F.one_hot(y,z.shape[1]).float())
    if not relative:
        return independent
    return .25*independent+.75*F.cross_entropy(z,y)


def schedule(data):
    rng = np.random.default_rng(17)
    order = []
    for k,(a,y) in data.items():
        w = int(k)
        assert len(a)==w*len(y) and max(y)<max(w,2)
        lengths = (a!=-1).sum(1).reshape(-1,w).max(1)
        ids = rng.permutation(len(y))
        size = 32//w
        for start in range(0,len(ids),size):
            idx = ids[start:start+size]
            order.append((k,idx,int(lengths[idx].max())))
    rng.shuffle(order)
    return order


def unpack():
    data = {}
    manifest = json.loads(Path('manifest.json').read_text())
    for k,item in manifest.items():
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['tokens_sha256']
        a = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
        if k=='blind':
            blind = a
            continue
        raw = Path(k+'.y').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['labels_sha256']
        data[k] = (a,list(raw))
    return data,blind


def restore(net,clf,path):
    params = {'net.'+k:v for k,v in net.named_parameters() if v.requires_grad}
    params.update({'head.'+k:v for k,v in clf.named_parameters()})
    state = load_file(str(path))
    assert params.keys()==state.keys()
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(state[k])
    return params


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
    data,blind = unpack()
    order = schedule(data)
    train = {}
    for k,(a,y) in data.items():
        w = int(k)
        x = torch.tensor(a.clip(min=0),device='cuda',dtype=torch.long)
        pos = torch.tensor((a!=-1).sum(1)-1,device='cuda')
        train[k] = x.view(-1,w,LIMIT),pos.view(-1,w),torch.tensor(y,device='cuda')
    preds = {}
    for name in ('parent','independent','relative'):
        torch.manual_seed(17)
        params = restore(net,clf,'parent.safetensors')
        info = {}
        if name!='parent':
            adapters = [v for k,v in params.items() if k.startswith('net.')]
            opt = torch.optim.AdamW([dict(params=adapters),dict(params=clf.parameters())],fused=True)
            begin = clock()
            for step,(k,idx,n) in enumerate(order):
                for g,lr in zip(opt.param_groups,(.000035,.00015)):
                    g['lr'] = lr*min(1,(step+1)/20)*(1-.9*step/len(order))
                opt.zero_grad(set_to_none=True)
                x,pos,y = train[k]
                h = pool(net,x[idx,:,:n].reshape(-1,n),pos[idx].flatten(),'lora')
                z = clf(h).view(-1,int(k))
                loss = objective(z,y[idx],name=='relative')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                opt.step()
            assert torch.isfinite(loss)
            info.update(seconds=clock()-begin,steps=len(order),trainable=sum(v.numel() for v in params.values()))
            save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
        with torch.no_grad():
            preds[name] = clf(extract(net,blind)).flatten().tolist()
            info['ms'] = timing(net,clf,'lora',blind)
        meta[name] = info
        print(name,info,clock()-start,flush=True)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
