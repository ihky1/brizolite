"""Frozen Qwen, separate state and criterion sequences and a joint bypass."""
from experiments.ray_v127 import (torch,nn,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,
    clock,load_base,adapt,head,pool,load_file,save_file,extract)
from experiments.ray_v121 import batches

MODES = ('joint','separate','no_polarity','no_pair','hybrid')


def segments(net,ids,pos,count):
    h = net(input_ids=ids,use_cache=False).last_hidden_state.float()
    # Contiguous token pools and an explicit end-of-sequence summary.
    bins = torch.arange(ids.size(1),device=h.device)[None,:]
    weights = F.one_hot((bins*(count-1)//pos[:,None].clamp_min(1)).clamp(max=count-1),count)
    weights = weights.float()*(bins<=pos[:,None])[...,None]
    return F.layer_norm(torch.bmm(weights.transpose(1,2),h)/weights.sum(1).clamp_min(1)[...,None],(h.size(-1),))


class Reasoner(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode = mode
        if mode!='joint':
            self.state = nn.Linear(1024,128,bias=False)
            self.criterion = nn.Linear(1024,128,bias=False)
            self.cross = nn.MultiheadAttention(128,4,batch_first=True,dropout=0.)
            self.semantic = nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))
            if mode!='no_polarity':
                self.polarity = nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
        if mode!='separate':
            self.joint = nn.Sequential(nn.Linear(1024,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,1))

    def forward(self,state,criterion,joint,prior):
        z = torch.zeros_like(prior)
        sign = None
        if self.mode!='joint':
            s,q = self.state(state),self.criterion(criterion)
            mask = state.abs().sum(-1)==0
            read = self.cross(q,s,s,key_padding_mask=mask,need_weights=False)[0]
            h = torch.cat((read,q,read*q),-1).mean(1)
            z = self.semantic(h).flatten()
            if self.mode!='no_polarity':
                sign = self.polarity(q.mean(1)).flatten()
                z = z*(-torch.tanh(sign*.5))
        if self.mode!='separate':
            z = z+self.joint(joint).flatten()+prior
        return z,sign


def objective(model,features,y,pol,natural):
    z,sign = model(*features)
    loss = F.binary_cross_entropy_with_logits(z,y)
    if sign is not None:
        loss = loss+.25*F.binary_cross_entropy_with_logits(sign,pol)
    if model.mode!='no_pair':
        # Compare every positive against every negative in each 4-row group.
        v = z.view(-1,4)
        g = y.view(-1,4)
        margins = v[:,:,None]-v[:,None,:]
        weights = g[:,:,None]*(1-g[:,None,:])
        loss = loss+.25*(weights*F.softplus(1-margins)).sum()/(4*len(v))
        dif = (v[:,::2].sigmoid()-v[:,1::2].sigmoid()).square()
        loss = loss+.4*(dif*natural[:,None]).mean()
    return loss


@torch.no_grad()
def cache(net,data,k,count):
    a = data[k]
    result = torch.empty(len(a),count,1024,device='cuda')
    for ids,pos,idx in batches(a,64):
        result[idx] = segments(net,ids,pos,count)
    index = np.fromfile(k+'.idx',dtype='<i4')
    return result[torch.tensor(index,dtype=torch.long,device='cuda')]


@torch.no_grad()
def timing(net,clf,models,data,n):
    arrays = {'joint':data['joint'][n:]}
    for k in ('criterion','state'):
        arrays[k] = data[k][np.fromfile(k+'.idx',dtype='<i4')[n:]]
    def inputs(k,i):
        row = arrays[k][i]
        length = int((row!=-1).sum())
        return torch.tensor(row[None,:length],device='cuda',dtype=torch.long),torch.tensor([length-1],device='cuda')
    times = {}
    for mode in ('parent','joint','separate','hybrid'):
        lat = []
        for i in range(35):
            start = clock()
            s=q=j=None
            if mode!='separate':
                j = pool(net,*inputs('joint',i),'lora')
                prior = clf(j).flatten()
            else:
                prior = torch.zeros(1,device='cuda')
            if mode in ('separate','hybrid'):
                s = segments(net,*inputs('state',i),9)
                q = segments(net,*inputs('criterion',i),5)
            if mode!='parent':
                models[mode](s,q,j,prior)
            lat.append((clock()-start)*1000)
        times[mode] = np.percentile(lat[5:],[50,95]).tolist()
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
    for k in ('joint','state','criterion'):
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==manifest[k]['tokens_sha256']
        data[k] = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    raw = Path('labels.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['labels']
    label = torch.tensor(list(raw),device='cuda',dtype=torch.float32).view(-1,8)
    y,pol = label[:,:4].flatten(),label[:,4:].flatten()
    n = manifest['train']
    assert len(y)==n
    parent = load_file('parent.safetensors')
    assert parent.keys()==params.keys()
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(parent[k])
        j = extract(net,data['joint'])
        prior = clf(j).flatten()
        s,q = cache(net,data,'state',9),cache(net,data,'criterion',5)
    features = (s,q,j,prior)
    meta['feature_s'] = clock()-start
    print('cache',meta['feature_s'],flush=True)
    preds = dict(parent=prior[n:].sigmoid().tolist())
    rng = np.random.default_rng(17)
    order = [torch.tensor(idx,device='cuda') for _ in range(6) for idx in rng.permutation(n//4).reshape(-1,8)]
    models = {}
    for mode in MODES:
        torch.manual_seed(17)
        model = Reasoner(mode).cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.00035,fused=True)
        begin = clock()
        for step,groups in enumerate(order):
            idx = (groups[:,None]*4+torch.arange(4,device='cuda')).flatten()
            opt.param_groups[0]['lr'] = .00035*(1-.9*step/len(order))
            opt.zero_grad(set_to_none=True)
            loss = objective(model,[x[idx] for x in features],y[idx],pol[idx],groups<manifest['natural_groups'])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        assert torch.isfinite(loss)
        info = dict(seconds=clock()-begin,steps=len(order),trainable=sum(p.numel() for p in model.parameters()))
        models[mode] = model.eval()
        with torch.no_grad():
            z,sign = model(*(x[n:] for x in features))
            preds[mode] = z.sigmoid().tolist()
            if sign is not None:
                preds[mode+'_sign'] = sign.sigmoid().tolist()
        save_file(model.state_dict(),out/f'{mode}.safetensors')
        meta[mode] = info
        print(mode,info,flush=True)
    meta['ms'] = timing(net,clf,models,data,n)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
