"""Ray Pulsar-18. Same training stream for two independent backbone arms."""
from experiments.ray_v171 import (torch, nn, F, np, Path, os, json, clock, save_file, verify,
    download, ThreadPoolExecutor, gc, Decision, batch, loss, temperatures, load_file, Update)
import sys


def install(lm):
    lm.requires_grad_(False)
    for layer in lm.model.language_model.layers:
        if hasattr(layer,'self_attn'):
            for key in ('q_proj','v_proj'):
                setattr(layer.self_attn,key,Update(getattr(layer.self_attn,key),rank=8))
    return {k:p for k,p in lm.named_parameters() if p.requires_grad}


def hidden(lm,x,m,bidir):
    text = lm.model.language_model
    mask = m
    if bidir:
        from transformers.masking_utils import create_recurrent_attention_mask
        emb = text.embed_tokens(x)
        mask = dict(full_attention=m[:,None,None,:].bool(),
                    linear_attention=create_recurrent_attention_mask(config=text.config,
                        inputs_embeds=emb,attention_mask=m))
    return text(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state


def decide(h,weight,head,kinds):
    z = F.linear(h,weight).float()
    if head is None:
        return z
    return head(h.float(),z,kinds)


def chunks(ids,limit,maximum):
    order = np.argsort(list(map(len,ids)),kind='stable')
    i = 0
    while i<len(order):
        size = min(maximum,len(order)-i)
        while size>1 and size*len(ids[order[i+size-1]])>limit:
            size -= 1
        yield order[i:i+size]
        i += size


def fit(lm,head,params,weight,blocks,ids,y,k,w,stats):
    opt = torch.optim.AdamW([dict(params=list(params.values()),lr=4e-5),
                             dict(params=head.parameters(),lr=3e-4)])
    rng = np.random.default_rng(18)
    dense = [row[0] for row in blocks]
    batches = [(False,g) for g in chunks(ids,2304,24)]+[(True,g) for g in chunks(dense,2304,16)]
    rng.shuffle(batches)
    start = clock()
    torch.cuda.reset_peak_memory_stats()
    stats['steps'] = len(batches)
    print('start train',len(batches),flush=True)
    total = 0
    costs = []
    trainable = list(params.values())+list(head.parameters())
    for step,(multi,g) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        x,m = batch(dense if multi else ids,g)
        bidir = bool(rng.integers(2))
        h = hidden(lm,x,m,bidir)
        if multi:
            pos = torch.tensor([blocks[i][1] for i in g],device=x.device)+(x.size(1)-m.sum(1))[:,None]
            h = h[torch.arange(len(g),device=x.device)[:,None],pos].reshape(-1,h.size(-1))
            h = h.repeat_interleave(3,dim=0)
            target = torch.tensor([blocks[i][2] for i in g],device=x.device).flatten()
            kind = torch.arange(3,device=x.device).repeat(len(g)*20)
            width = torch.tensor([4,2,5],device=x.device).repeat(len(g)*20)
        else:
            h = h[:,-1]
            target,kind,width = y[g],k[g],w[g]
        z = decide(h,weight,head,kind)
        cost = loss(z,target,width,kind)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        total += len(target)
        costs.append(cost.item())
        if step%100==0:
            print('step',step,total,round(np.mean(costs[-100:]),4),clock()-start,flush=True)
    assert total==262144
    stats.update(train_s=clock()-start,loss=costs,decisions=total,train_peak=torch.cuda.max_memory_allocated())


@torch.no_grad()
def score(lm,head,weight,ids,k,w,bidir):
    out = torch.empty(len(ids),10,device='cuda')
    for idx in chunks(ids,12000,48):
        h = hidden(lm,*batch(ids,idx),bidir)[:,-1]
        out[idx] = decide(h,weight,head,k[idx])
    assert torch.isfinite(out).all()
    return out.masked_fill(torch.arange(10,device='cuda')>=w[:,None],-1e4)


@torch.no_grad()
def measure(lm,head,weight,ids,k,w,bidir):
    times = []
    gc.collect()
    torch.cuda.empty_cache()
    for j in range(-4,40):
        i = (j%10)*100+(j*13)%100
        if j==0:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        h = hidden(lm,*batch(ids,[i]),bidir)[:,-1]
        z = decide(h,weight,head,k[i:i+1])
        z.masked_fill(torch.arange(10,device='cuda')>=w[i],-1e4).argmax(1).cpu()
        if j>=0:
            times.append(1000*(clock()-start))
    return dict(samples=times,ms=np.percentile(times,[50,95]).tolist(),peak=torch.cuda.max_memory_allocated())


def run(key):
    from transformers import Qwen3_5ForConditionalGeneration
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    for name,digest in read('data')['hashes'].items():
        verify(Path(name),digest)
    info = read('meta')
    n,c,t = info['splits']
    assert len(info['labels'])==n+c
    y,k,w = [torch.tensor(info[name],device='cuda') for name in ('labels','types','widths')]
    ids = {view:[v.tolist() for v in np.split(np.fromfile(view+'.bin',dtype='<i4'),np.cumsum(info[view])[:-1])]
           for view in ('once','twice')}
    spec = read('models')[key]
    start = clock()
    torch.backends.cuda.enable_cudnn_sdp(False)
    stats = dict(device=torch.cuda.get_device_name(),timing={},temps={})
    preds = {}
    Path(key).mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name:download(key,spec,name),spec['files']))
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(key,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    weight = lm.lm_head.weight[info['letters']].detach()
    stats['backbone'] = sum(p.numel() for p in lm.parameters())
    dim = weight.size(1)
    control = None
    if key=='base':
        control = Decision(dim).cuda().eval().requires_grad_(False)
        control.load_state_dict(load_file('distilled.safetensors'))
        stats['temps']['control'] = read('previous')['temps']['distilled_twice']
    print('control',key,clock()-start,flush=True)
    preds['control'] = score(lm,control,weight,ids['twice'],k[n+c:],w[n+c:],False).tolist()
    stats['timing']['control'] = measure(lm,control,weight,ids['twice'],k[n+c:],w[n+c:],False)
    del control
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(18)
    params = install(lm)
    assert len(params)==32
    head = Decision(dim).cuda()
    stats['adapter'] = sum(p.numel() for p in params.values())
    stats['trainable'] = stats['adapter']+sum(p.numel() for p in head.parameters())
    fit(lm,head,params,weight,read('blocks'),ids['once'][:n],y,k,w,stats)
    save_file({**{name:p.detach() for name,p in params.items()},
               **{'head.'+name:p for name,p in head.state_dict().items()}},str(out/(key+'.safetensors')))
    lm.eval()
    head.eval()
    for mode in ('noncausal','causal','twice'):
        print('eval',mode,clock()-start,flush=True)
        view = 'twice' if mode=='twice' else 'once'
        seq = ids['once'][n:] if view=='once' else [*read_twice_cal(c),*ids['twice']]
        z = score(lm,head,weight,seq,k[n:],w[n:],mode=='noncausal')
        stats['temps'][mode] = [temperatures(z[:c][k[n:n+c]==typ],y[n:][k[n:n+c]==typ]) for typ in range(3)]
        preds[mode] = z[c:].tolist()
        stats['timing'][mode] = measure(lm,head,weight,seq[c:],k[n+c:],w[n+c:],mode=='noncausal')
    stats['total_s'] = clock()-start
    (out/(key+'-training.json')).write_text(json.dumps(stats,indent=2))
    (out/(key+'-predictions.json')).write_text(json.dumps(preds))


def read_twice_cal(c):
    rows = json.loads(Path('cal.json').read_text())
    assert len(rows)==c
    return rows


if __name__=='__main__':
    run(sys.argv[1])
