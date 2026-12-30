"""Matched update schedules with and without list visibility and interventions."""
from experiments.ray_v14 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,clock,
    load_base,adapt,head,pool,save_file,extract,timing,restore,objective)


def grouped(z,y):
    # Rows 0/1 change an answer, 2/3 preserve it. Columns share candidate identity.
    h = z.view(-1,4,4)
    t = y.view(-1,4)
    def switch(i,j):
        diff = h[:,i]-h[:,j]
        delta = diff.gather(1,t[:,[i,j]])
        return F.softplus(1-delta[:,0]+delta[:,1]).mean()
    consistency = (h[:,2].softmax(1)-h[:,3].softmax(1)).square().sum(1).mean()
    return objective(z,y,True)+.15*switch(0,1)+.075*(switch(0,2)+switch(1,3))+.3*consistency


def unpack():
    data = {}
    for k,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        if k in ('targets','binary'):
            data[k] = np.frombuffer(raw,'u1').astype('int64')
        else:
            data[k] = np.frombuffer(raw,'<i4').reshape(-1,LIMIT)
    return data


def schedule():
    rng = np.random.default_rng(17)
    order = []
    for kind,start,count,size,step in [('groups',0,1024,4,8),('public',1024,128,1,8),('replay',0,1024,1,32)]:
        ids = np.arange(start,start+count).reshape(-1,size)
        rng.shuffle(ids)
        order.extend((kind,i) for i in ids.reshape(-1,step))
    rng.shuffle(order)
    return order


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
    data = unpack()
    order = schedule()
    preds = {}
    for name,mode in [('parent','solo'),('visible','joint'),('single','solo'),('list','joint'),('combined','joint')]:
        torch.manual_seed(17)
        params = restore(net,clf,'parent.safetensors')
        info = {}
        if name not in ('parent','visible'):
            adapters = [v for k,v in params.items() if k.startswith('net.')]
            opt = torch.optim.AdamW([dict(params=adapters),dict(params=clf.parameters())],fused=True)
            begin = clock()
            for step,(kind,idx) in enumerate(order):
                for g,lr in zip(opt.param_groups,(.000035,.00015)):
                    g['lr'] = lr*min(1,(step+1)/20)*(1-.9*step/len(order))
                opt.zero_grad(set_to_none=True)
                replay = kind=='replay'
                w = 1 if replay else 4
                a = data['replay' if replay else mode].reshape(-1,w,LIMIT)[idx].reshape(-1,LIMIT)
                y = torch.tensor(data['binary' if replay else 'targets'][idx],device='cuda')
                lengths = (a!=-1).sum(1)
                x = torch.tensor(a[:,:lengths.max()].clip(min=0),device='cuda',dtype=torch.long)
                z = clf(pool(net,x,torch.tensor(lengths-1,device='cuda'),'lora')).view(-1,w)
                loss = grouped(z,y) if kind=='groups' and name=='combined' else objective(z,y,True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                opt.step()
            assert torch.isfinite(loss)
            info.update(seconds=clock()-begin,steps=len(order),trainable=sum(v.numel() for v in params.values()))
            save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
        with torch.no_grad():
            blind = np.concatenate([data[mode+'_test'],data['retention']])
            preds[name] = clf(extract(net,blind)).flatten().tolist()
            info['ms'] = timing(net,clf,'lora',blind)
        meta[name] = info
        print(name,info,clock()-start,flush=True)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
