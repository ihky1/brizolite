"""Matched training from Nova-12.1 with optional latent intervention prediction."""
from experiments.ray_v121 import (torch, nn, F, np, Path, os, json, hashlib, WEIGHTS,
    LIMIT, clock, load_base, adapt, head, pool, batches, timing, load_file, save_file)


class Prism(nn.Module):
    def __init__(self,width=1024):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(width+1,256),nn.GELU(),nn.Linear(256,width))

    def forward(self,h,change):
        edit = change[:,None]*h.new_tensor([[-1,-1,1,1]])/18
        target = h.detach().view(-1,4,h.size(1)).roll(2,1).flatten(0,1)
        pred = h+self.delta(torch.cat([h,edit.reshape(-1,1)],1))
        return F.mse_loss(pred,target),F.mse_loss(h.detach(),target)


def schedule(lengths,n):
    rng = np.random.default_rng(17)
    steps = []
    for kind,start,end,size in [('edit',0,n,128),('teacher',n,n+24576,128),
                                ('text',n+24576,len(lengths),64)]:
        ids = np.arange(start,end).reshape(-1,4 if kind!='text' else 1)
        rng.shuffle(ids)
        if kind=='text':
            ids = ids[np.argsort(lengths[ids[:,0]])]
        for j in range(0,ids.size,size):
            i = ids.reshape(-1)[j:j+size]
            steps.append((kind,i,int(lengths[i].max())))
    rng.shuffle(steps)
    return steps


@torch.no_grad()
def evaluate(net,clf,data,out,name):
    result = {}
    for key,a in data.items():
        scores = torch.empty(len(a),device='cuda')
        for ids,pos,idx in batches(a):
            scores[idx] = clf(pool(net,ids,pos,'lora')).flatten()
        assert torch.isfinite(scores).all()
        result[key] = scores.tolist()
    (out/f'{name}.json').write_text(json.dumps(result))
    return timing(net,clf,'lora',data['transfer'])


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
    parent = load_file('parent.safetensors')
    assert parent.keys()==params.keys()
    data = {}
    manifest = json.loads(Path('manifest.json').read_text())
    for k,item in manifest.items():
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['tokens_sha256']
        data[k] = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    train = data.pop('train')
    lengths = (train!=-1).sum(1)
    x = torch.tensor(train.clip(min=0),device='cuda',dtype=torch.long)
    last = torch.tensor(lengths-1,device='cuda')
    def vector(k):
        a = np.fromfile(k+'.f32','<f4')
        assert hashlib.sha256(a).hexdigest()==manifest['train'][k]
        return torch.tensor(a,device='cuda')
    y,change = vector('labels'),vector('change')
    order = schedule(lengths,len(change)*4)
    for name in ('ray','prism'):
        torch.manual_seed(17)
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(parent[k])
        if name=='ray':
            meta['parent_ms'] = evaluate(net,clf,data,out,'parent')
        aux = Prism().cuda() if name=='prism' else None
        groups = [dict(params=clf.parameters()),dict(params=list(adapters.values()))]
        if aux is not None:
            groups.append(dict(params=aux.parameters()))
        opt = torch.optim.AdamW(groups,fused=True)
        weights = [p for g in opt.param_groups for p in g['params']]
        begin = clock()
        errors = []
        for i,(kind,idx,n) in enumerate(order):
            for g,lr in zip(opt.param_groups,(.00015,.000045,.001)):
                g['lr'] = lr*min(1,(i+1)/100)*(1-.9*i/len(order))
            opt.zero_grad(set_to_none=True)
            h = pool(net,x[idx,:n],last[idx],'lora')
            z = clf(h).flatten()
            loss = F.binary_cross_entropy_with_logits(z,y[idx])
            if kind!='text':
                a,b,c,d = z.view(-1,4).unbind(1)
                loss = loss+.25*F.softplus(-torch.cat([a-b,a-c,d-b,d-c])).mean()
            if aux is not None and kind=='edit':
                pred,copy = aux(h,change[idx[::4]//4])
                loss = loss+.2*pred
                errors.append(torch.stack([pred.detach(),copy]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights,1.)
            opt.step()
            if i%500==0:
                print(name,i,len(order),loss.item(),clock()-begin,flush=True)
        assert torch.isfinite(loss)
        info = dict(seconds=clock()-begin,steps=len(order),trainable=sum(p.numel() for p in weights))
        if errors:
            info['last100_train_mse_pred_copy'] = torch.stack(errors[-100:]).mean(0).tolist()
            save_file(aux.state_dict(),out/'predictor.safetensors')
        save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
        info['ms'] = evaluate(net,clf,data,out,name)
        meta[name] = info
        meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
        (out/'training.json').write_text(json.dumps(meta,indent=2))
        print(info,flush=True)


if __name__=='__main__':
    main()
