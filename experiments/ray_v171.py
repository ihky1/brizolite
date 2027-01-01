"""Nova-17.1. Fixed teacher mixture and low rank updates inside Qwen3.5."""
from experiments.ray_v17 import (torch, nn, F, np, Path, os, json, clock, save_file, verify,
    download, ThreadPoolExecutor, gc, Decision, features, batch, loss, extract, temperatures)
from safetensors.torch import load_file


class Update(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.base(x) + 2*self.b(self.a(x.float())).to(x.dtype)


def install(lm):
    last = lm.model.language_model.layers[-1]
    assert hasattr(last,'self_attn')
    for block, names in [(last.self_attn,['q_proj','v_proj','o_proj']),
                         (last.mlp,['up_proj','gate_proj','down_proj'])]:
        for name in names:
            setattr(block,name,Update(getattr(block,name)))
    return {k:p for k,p in lm.named_parameters() if p.requires_grad}


def route(z, kind, temp):
    # Score needs the full distribution. For discrete decisions only reread close calls.
    p = (z/temp[kind,None]).softmax(1)
    top = p.topk(2).values
    return (kind==2) | (top[:,0]-top[:,1]<.55)


def flash_order(z,kinds):
    z = z.clone()
    z[kinds==1,:2] = z[kinds==1,:2].flip(1)
    return z


@torch.no_grad()
def flash(ids,kinds):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from transformers.masking_utils import create_recurrent_attention_mask
    cfg = json.loads(Path('flash/decision_config.json').read_text())
    lm = Qwen3_5Model.from_pretrained('flash',local_files_only=True,dtype=torch.bfloat16,
                                       attn_implementation='sdpa').eval().cuda()
    w = load_file('flash/readout.safetensors')['weight'][:10].to('cuda',torch.bfloat16)

    def noncausal(module,args,kw):
        emb = kw.get('inputs_embeds')
        if emb is None:
            emb = module.embed_tokens(kw['input_ids'])
        m = kw['attention_mask']
        kw['attention_mask'] = dict(full_attention=m[:,None,None,:].bool(),
            linear_attention=create_recurrent_attention_mask(config=module.config,inputs_embeds=emb,attention_mask=m))
        return args,kw

    lm.language_model.register_forward_pre_hook(noncausal,with_kwargs=True)
    z = torch.empty(len(ids),10,device='cuda')
    for idx in np.array_split(np.argsort(list(map(len,ids))),len(ids)//48+1):
        x,m = batch(ids,idx)
        h = lm(input_ids=x,attention_mask=m,use_cache=False).last_hidden_state
        z[idx] = F.linear(h[:,-1],w).float()/cfg['temperature']
    return flash_order(z,kinds)


def train(lm,ids,letters,y,width,kinds,soft,out,stats):
    torch.manual_seed(17)
    params = install(lm)
    stats['trainable'] = sum(p.numel() for p in params.values())
    opt = torch.optim.AdamW(params.values(),lr=.00008)
    rng = np.random.default_rng(17)
    start = clock()
    torch.cuda.reset_peak_memory_stats()
    views = [ids['twice' if i else 'once'][j] for j,i in enumerate(rng.integers(2,size=len(soft)))]
    order = np.argsort(list(map(len,views)))
    batches = list(np.array_split(order,len(order)//32))
    rng.shuffle(batches)
    costs = []
    for step,idx in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        x,m = batch(views,idx)
        z = lm(input_ids=x,attention_mask=m,use_cache=False,logits_to_keep=1).logits[:,-1,letters].float()
        cost = loss(z,y[idx],width[idx],kinds[idx],soft[idx])
        cost.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        costs.append(cost.item())
        if step%64==0:
            print('LoRA',step,np.mean(costs[-64:]),clock()-start,flush=True)
    stats.update(train_s=clock()-start,loss=costs,train_peak=torch.cuda.max_memory_allocated())
    save_file({k:v.detach().contiguous() for k,v in params.items()},str(out/'adapter.safetensors'))


@torch.no_grad()
def measure(lm,ids,letters,width,kinds,temps,head=None,mode='adaptive'):
    samples = []
    gc.collect()
    torch.cuda.empty_cache()
    for j in range(-4,40):
        i = (j%10)*100+(j*13)%100
        k = kinds[i:i+1]
        if j==0:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        for view in (['once','twice'] if mode=='adaptive' else [mode]):
            h,z = features(lm,*batch(ids[view],[i]),letters)
            if head is not None:
                z = head(h.float(),z,k)
            z.masked_fill_(torch.arange(10,device=z.device)>=width[i],-1e4)
            if mode=='adaptive' and view=='once' and route(z,k,temps).item():
                continue
            z.argmax(1).cpu()
            break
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
    y,k,w = [torch.tensor(info[key],device='cuda') for key in ('labels','types','widths')]
    mask = torch.arange(10,device='cuda')[None]>=w[:,None]
    ids = {key:[v.tolist() for v in np.split(np.fromfile(key+'.bin',dtype='<i4'),np.cumsum(info[key])[:-1])]
           for key in ('once','twice','flash')}
    test = {v:ids[v][n+c:] for v in ('once','twice')}
    letters = info['letters']
    spec = read('models')
    start = clock()
    stats = dict(device=torch.cuda.get_device_name(),timing={},temps={},teacher_correct={})
    preds = {}
    teachers = []
    with ThreadPoolExecutor(6) as pool:
        jobs = {}
        for key in ('flash','know','base'):
            Path(key).mkdir(exist_ok=True)
            jobs[key] = [pool.submit(download,key,spec[key],name) for name in spec[key]['files']]
        for key in jobs:
            for job in jobs[key]:
                job.result()
            gc.collect()
            torch.cuda.empty_cache()
            print(key,clock()-start,flush=True)
            if key=='flash':
                z = flash(ids[key],k[:n])
            else:
                lm = Qwen3_5ForConditionalGeneration.from_pretrained(key,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
                stats[key+'_parameters'] = sum(p.numel() for p in lm.parameters())
                if key=='base':
                    break
                (_,z),stats['know_s'] = extract(lm,ids['twice'],letters)
                preds['know'] = z[n+c:].masked_fill(mask[n+c:],-1e4).tolist()
                stats['timing']['know'] = measure(lm,test,letters,w[n+c:],k[n+c:],None,mode='twice')
                del lm,_
            z = z[:n].masked_fill(mask[:n],-1e4)
            assert torch.isfinite(z).all()
            stats['teacher_correct'][key] = int((z.argmax(1)==y[:n]).sum())
            teachers.append((z/2).softmax(1))
    head = Decision(lm.config.text_config.hidden_size).cuda().eval().requires_grad_(False)
    head.load_state_dict(load_file('distilled.safetensors'))
    h,z = extract(lm,test['twice'],letters)[0]
    preds['nova17'] = head(h.float(),z,k[n+c:]).masked_fill(mask[n+c:],-1e4).tolist()
    stats['temps']['nova17'] = read('previous')['temps']['distilled_twice']
    stats['timing']['nova17'] = measure(lm,test,letters,w[n+c:],k[n+c:],None,head,'twice')
    print('teachers complete',clock()-start,flush=True)
    train(lm,ids,letters,y,w,k,sum(teachers)/2,out,stats)
    stats['total_parameters'] = stats['base_parameters']+stats['trainable']
    raw = {}
    for view in ('once','twice'):
        z = extract(lm,ids[view][n:],letters)[0][1].masked_fill(mask[n:],-1e4)
        raw[view] = z
        if view=='once':
            gate = torch.tensor([temperatures(z[:c][k[n:n+c]==typ],y[n:][k[n:n+c]==typ]) for typ in range(3)],device='cuda')
    again = route(raw['once'],k[n:],gate)
    stats['gate'] = gate.tolist()
    stats['reread'] = again[c:].tolist()
    raw['adaptive'] = torch.where(again[:,None],raw['twice'],raw['once'])
    for view,z in raw.items():
        stats['temps'][view] = [temperatures(z[:c][k[n:n+c]==typ],y[n:][k[n:n+c]==typ]) for typ in range(3)]
        preds[view] = z[c:].tolist()
        stats['timing'][view] = measure(lm,test,letters,w[n+c:],k[n+c:],gate,mode=view)
    stats['total_s'] = clock()-start
    (out/'training.json').write_text(json.dumps(stats,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds))


if __name__=='__main__':
    run()
