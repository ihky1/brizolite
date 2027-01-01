"""Frozen hybrid backbone, typed residual readout, gold and teacher controls."""
from experiments.ray_v162 import torch,F,np,Path,os,json,clock,save_file,verify,download,ThreadPoolExecutor,gc
from experiments.ray_v15 import temperatures
from torch import nn


class Decision(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.shared = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU())
        self.out = nn.Linear(256,30)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,h,prior,kind):
        values = self.out(self.shared(h)).reshape(-1,3,10)
        return prior+values[torch.arange(len(kind),device=h.device),kind].clamp(-4,4)


def loss(z,y,width,kind,soft=None):
    levels = torch.arange(10,device=z.device)[None]
    masked = z.masked_fill(levels>=width[:,None],-1e4)
    ce = F.cross_entropy(masked,y,reduction='none')
    if soft is not None:
        kd = -4*(soft*F.log_softmax(masked/2,1)).sum(1)
        ce = .65*ce+.35*kd
    p = masked.softmax(1)
    ordinal = ((p*levels).sum(1)-y)/(width-1)
    return (ce+(kind==1)*(p[:,1]-y).square()+(kind==2)*ordinal.abs()).mean()


def train(data,teacher,kinds,widths,labels,n,name,out):
    torch.manual_seed(17)
    model = Decision(data['once'][0].size(1)).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=0.0004)
    start = clock()
    for epoch in range(4):
        for batch in torch.randperm(n*2,device='cuda').split(256):
            idx = batch%n
            select = (batch>=n)[:,None]
            h,z = [torch.where(select,a[idx],b[idx]) for a,b in zip(data['twice'],data['once'])]
            opt.zero_grad(set_to_none=True)
            logits = model(h.float(),z,kinds[idx])
            cost = loss(logits,labels[idx],widths[idx],kinds[idx],None if teacher is None else teacher[idx])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    seconds = clock()-start
    save_file(model.state_dict(),str(out/(name+'.safetensors')))
    return model.eval(),seconds


def batch(ids,idx):
    length = max(len(ids[i]) for i in idx)
    x = torch.tensor([[248044]*(length-len(ids[i]))+ids[i] for i in idx],device='cuda')
    sizes = torch.tensor([len(ids[i]) for i in idx],device='cuda')
    mask = torch.arange(length,device='cuda')[None]>=(length-sizes[:,None])
    return x,mask.long()


def features(lm,x,mask,letters):
    captured = []
    handle = lm.lm_head.register_forward_pre_hook(lambda module,args:captured.append(args[0][:,-1].detach().clone()))
    try:
        z = lm(input_ids=x,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1,letters].float()
    finally:
        handle.remove()
    return captured[0],z


@torch.no_grad()
def extract(lm,ids,letters):
    start = clock()
    vals = torch.empty((len(ids),lm.config.text_config.hidden_size),device='cuda',dtype=torch.bfloat16)
    z = torch.empty(len(ids),10,device='cuda')
    order = np.argsort(list(map(len,ids)))
    i = 0
    while i<len(ids):
        size = min(64,max(4,20000//len(ids[order[min(i+63,len(ids)-1)]])))
        idx = order[i:i+size]
        h,v = features(lm,*batch(ids,idx),letters)
        vals[idx],z[idx] = h.bfloat16(),v
        if i%2048==0:
            print('features',i,len(ids),clock()-start,flush=True)
        i += len(idx)
    assert torch.isfinite(vals).all() and torch.isfinite(z).all()
    return (vals,z),clock()-start


@torch.no_grad()
def timing(lm,ids,letters,kind,width,head):
    gc.collect()
    torch.cuda.empty_cache()
    samples = []
    for j in range(-4,40):
        i = len(ids)-1640+(j%10)*100+(j*13)%100
        x,mask = batch(ids,[i])
        valid = torch.arange(10,device='cuda')<width[i]
        if j==0:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        h,z = features(lm,x,mask,letters)
        if head is not None:
            z = head(h.float(),z,kind[i:i+1])
        z.masked_fill(~valid,-torch.inf).argmax(1).cpu()
        if j>=0:
            samples.append(1000*(clock()-start))
    return dict(samples=samples,ms=np.percentile(samples,[50,95]).tolist(),peak=torch.cuda.max_memory_allocated())


def run():
    from transformers import Qwen3_5ForConditionalGeneration
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=False)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    for name,digest in read('data')['hashes'].items():
        verify(Path(name),digest)
    info = read('meta')
    n,c,t = info['splits']
    assert len(info['labels'])==n+c
    labels = torch.tensor(info['labels'],device='cuda')
    kinds = torch.tensor(info['types'],device='cuda')
    widths = torch.tensor(info['widths'],device='cuda')
    mask = torch.arange(10,device='cuda')[None]>=widths[:,None]
    ids = {k:np.split(np.fromfile(k+'.bin',dtype='<i4'),np.cumsum(info[k])[:-1]) for k in ('once','twice')}
    ids = {k:[v.tolist() for v in rows] for k,rows in ids.items()}
    letters = info['letters']
    spec = read('models')
    start = clock()
    stats = dict(device=torch.cuda.get_device_name(),timing={},temps={},train_s={},extract_s={})
    preds = {}
    with ThreadPoolExecutor(5) as pool:
        jobs = {}
        for key in ('know','base'):
            Path(key).mkdir(exist_ok=True)
            jobs[key] = [pool.submit(download,key,spec[key],name) for name in spec[key]['files']]
        for key in ('know','base'):
            for job in jobs[key]:
                job.result()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(key,clock()-start,flush=True)
            lm = Qwen3_5ForConditionalGeneration.from_pretrained(key,local_files_only=True,
                dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
            stats[key+'_parameters'] = sum(p.numel() for p in lm.parameters())
            if key=='know':
                (_,teacher),stats['extract_s']['know'] = extract(lm,ids['twice'],letters)
                teacher.masked_fill_(mask,-1e4)
                preds['know'] = teacher[n+c:].tolist()
                stats['teacher_correct'] = int((teacher[:n].argmax(1)==labels[:n]).sum())
                soft = (teacher[:n]/2).softmax(1)
                stats['teacher_peak'] = torch.cuda.max_memory_allocated()
                stats['timing']['know'] = timing(lm,ids['twice'],letters,kinds,widths,None)
                del teacher,lm,_
    data = {}
    for key in ids:
        data[key],stats['extract_s'][key] = extract(lm,ids[key],letters)
    models = {}
    for name,targets in [('gold',None),('distilled',soft)]:
        models[name],stats['train_s'][name] = train(data,targets,kinds,widths,labels,n,name,out)
    stats['trainable'] = sum(p.numel() for p in models['gold'].parameters())
    stats['peak'] = torch.cuda.max_memory_allocated()
    with torch.no_grad():
        for key,(h,z) in data.items():
            for name,head in [('base',None),*models.items()]:
                arm = name+'_'+key
                logits = (z if head is None else head(h.float(),z,kinds)).masked_fill(mask,-1e4)
                assert torch.isfinite(logits).all()
                temps = []
                for typ in range(3):
                    idx = torch.where(kinds[n:n+c]==typ)[0]+n
                    temps.append(temperatures(logits[idx],labels[idx]))
                stats['temps'][arm] = temps
                preds[arm] = logits[n+c:].tolist()
            stats['timing']['distilled_'+key] = timing(lm,ids[key],letters,kinds,widths,models['distilled'])
    stats['total_s'] = clock()-start
    (out/'training.json').write_text(json.dumps(stats,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds))


if __name__=='__main__':
    run()
