"""One bounded training job. Test labels and published S1MB results stay local."""
import requests
from experiments.ray_v161 import (torch,F,np,Path,os,json,clock,load_base,save_file,load_file,
    last,Corpus,restore,verify,fetch,ThreadPoolExecutor,gc,measure,correction,extract_slice)
from experiments.ray_v15 import batches,adapt,merge

MODES = ('adaptive','nimble','q35')


def download(key,spec,name):
    path = Path(key)/name
    if not path.exists():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
        offset = 0
        for attempt in range(3):
            try:
                with requests.get(url,stream=True,timeout=(15,80),
                        headers={'Range':f'bytes={offset}-'} if offset else {}) as r:
                    r.raise_for_status()
                    if r.status_code==206:
                        assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
                    else:
                        offset = 0
                    with path.open('ab' if offset else 'wb') as f:
                        for part in r.iter_content(4*1024**2):
                            offset += f.write(part)
                break
            except requests.RequestException:
                if attempt==2:
                    raise
    verify(path,spec['files'][name])


@torch.no_grad()
def teachers(views,widths,stats):
    from transformers import Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    model = Qwen3_5ForConditionalGeneration.from_pretrained('q35',local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
    result = {}
    letters = views['letters']
    for key in ('q35','nimble'):
        if key=='nimble':
            model = PeftModel.from_pretrained(model,'nimble',local_files_only=True).merge_and_unload().eval()
        start = clock()
        ids = views[key]
        lengths = np.array(list(map(len,ids)))
        z = torch.empty(len(ids),6,device='cuda')
        for step,idx in enumerate(np.array_split(np.argsort(lengths),(len(ids)+47)//48)):
            length = lengths[idx].max()
            x = torch.tensor([[248044]*(length-len(ids[i]))+ids[i] for i in idx],device='cuda')
            mask = torch.arange(length,device='cuda')[None]>=(length-torch.tensor(lengths[idx],device='cuda'))[:,None]
            logits = model(input_ids=x,attention_mask=mask.long(),use_cache=False,logits_to_keep=1).logits
            z[idx] = logits[:,-1,letters].float()
            if step%16==0:
                print(key,step,clock()-start,flush=True)
        assert torch.isfinite(z).all()
        result[key] = z.masked_fill(torch.arange(6,device='cuda')[None]>=widths[:,None],-1e4)
        stats[key] = dict(seconds=clock()-start,parameters=sum(p.numel() for p in model.parameters()))
    return result


def margin(z,y):
    correct = z.gather(1,y[:,None]).squeeze(1)
    wrong = z.masked_fill(F.one_hot(y,z.shape[1]).bool(),-torch.inf).amax(1)
    return correct-wrong


def loss(z,y,parent,soft):
    ce = F.cross_entropy(z,y,reduction='none')
    kd = -4*(soft*F.log_softmax(z/2,1)).sum(1)
    mix = torch.where(soft.sum(1)>0,.75*ce+.25*kd,ce)
    floor = margin(parent,y).clamp(0,.5)
    penalty = (parent.argmax(1)==y)*F.relu(floor-margin(z,y))
    return (mix+.5*penalty).mean()


def trusted(teacher,labels,parent,groups,n):
    # Independent 128-item gates in the same order as the four training sources.
    g = 512
    a = (teacher[:g].argmax(1)==labels[n:n+g]).view(4,-1).sum(1)
    b = (parent[n:n+g].argmax(1)==labels[n:n+g]).view(4,-1).sum(1)
    permit = (a>=b)&(a>=72)
    pred = teacher[g:g+len(groups)]
    use = permit[groups] & (pred.argmax(1)==labels[:len(groups)])
    soft = torch.zeros_like(parent[:n])
    soft[:len(groups)] = (pred/2).softmax(1)*use[:,None]
    return soft,dict(teacher=a.tolist(),parent=b.tolist(),permit=permit.tolist(),used=int(use.sum()))


def fit(lm,head,proj,info,corpus,parent,soft,y,out):
    torch.manual_seed(17)
    upper = lm.model.layers[-8:]
    # Use a view of the same transformer blocks. No new backbone copy.
    from types import SimpleNamespace
    view = SimpleNamespace(layers=upper)
    adapt(view)
    params = {k:p for k,p in lm.model.named_parameters() if p.requires_grad}
    assert len(params)==32
    opt = torch.optim.AdamW(params.values(),lr=2e-5,fused=True)
    n = info['splits'][0]
    plan = batches(np.array(info['widths'][:n]),corpus.lengths[:n],17,48)
    start = clock()
    for i,(w,idx) in enumerate(plan):
        opt.param_groups[0]['lr'] = 2e-5*min(1,(i+1)/25)*(1-.9*i/len(plan))
        opt.zero_grad(set_to_none=True)
        h = last(lm.model,*corpus.batch(idx))
        z = (h@proj.T+head(h))[:,:w]
        cost = loss(z,y[idx],parent[idx,:w],soft[idx,:w])
        cost.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        if i%80==0:
            print(out,i,clock()-start,flush=True)
    seconds = clock()-start
    save_file({k:p.detach() for k,p in params.items()},str(out))
    merge(view)
    return dict(seconds=seconds,steps=len(plan),trainable=sum(v.numel() for v in params.values()))


def run():
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=False)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    for name,digest in read('data')['hashes'].items():
        verify(Path(name),digest)
    verify(Path('ray4B.safetensors'),read('checksums')['ray4B.safetensors'])
    verify(Path('gold.safetensors'),read('prev')['gold.safetensors'])
    info = read('meta')
    corpus = Corpus(np.fromfile('direct.bin',dtype='<i4'),info['lengths'])
    n,c,t = info['splits']
    g,tn = info['gate_n'],info['teacher_n']
    assert len(info['labels'])==n+c and len(corpus.lengths)==n+c+t
    widths = torch.tensor(info['widths'],device='cuda')
    y = torch.tensor(info['labels'],device='cuda')
    stats = dict(device=torch.cuda.get_device_name(),arms={},gates={})
    begin = clock()
    with ThreadPoolExecutor(5) as pool:
        jobs = []
        for key,spec in read('teachers').items():
            jobs.extend(pool.submit(download,key,spec,name) for name in spec['files'] if not name.endswith('.py'))
        Path('4B').mkdir()
        spec = read('models')['4B']
        student = [pool.submit(fetch,'4B',spec,name) for name in spec['files']]
        for job in jobs:
            job.result()
        print('teachers ready',clock()-begin,flush=True)
        raw = teachers(read('views'),torch.cat([widths[n:n+g],widths[:tn],widths[n+c:n+c+640]]),stats)
        stats['teacher_peak'] = torch.cuda.max_memory_allocated()
        for job in student:
            job.result()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _,lm = load_base('4B','cuda')
    restore(lm.model,'ray4B.safetensors')
    head = correction(lm.config.hidden_size)
    head.load_state_dict(load_file('gold.safetensors'))
    head.cuda().eval().requires_grad_(False)
    proj = lm.lm_head.weight[info['ids']].float()
    with torch.no_grad():
        parent = torch.empty(n+g,6,device='cuda')
        for idx in np.array_split(np.argsort(corpus.lengths[:n+g]),(n+g+95)//96):
            h = last(lm.model,*corpus.batch(idx))
            parent[idx] = h@proj.T+head(h)
        parent.masked_fill_(torch.arange(6,device='cuda')[None]>=widths[:n+g,None],-1e4)
    groups = torch.tensor(info['groups'],device='cuda')
    targets = {'adaptive':torch.zeros_like(parent[:n])}
    for key,z in raw.items():
        targets[key],stats['gates'][key] = trusted(z,y,parent,groups,n)
    print('gates',stats['gates'],flush=True)
    predictions = {"teacher_"+key:z[-640:].tolist() for key,z in raw.items()}
    # Reserve the gate exclusively for selecting teachers. Calibrate on 2,048 rows.
    scoring = dict(info,splits=[n+g,c-g,t],labels=info['labels'])
    for mode in ('gold',*MODES):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        train = None
        if mode!='gold':
            backup = [p.detach().cpu().clone() for layer in lm.model.layers[-8:]
                      for p in (layer.self_attn.q_proj.weight,layer.self_attn.v_proj.weight)]
            train = fit(lm,head,proj,info,corpus,parent,targets[mode],y,out/(mode+'.safetensors'))
            train['peak'] = torch.cuda.max_memory_allocated()
            originals = backup
            del backup
        meta,z = measure(lm,proj,corpus,scoring,head)
        if mode!='gold':
            with torch.no_grad():
                for p,v in zip([p for layer in lm.model.layers[-8:] for p in
                    (layer.self_attn.q_proj.weight,layer.self_attn.v_proj.weight)],originals,strict=True):
                    p.copy_(v)
            del originals,v,p
        stats['arms'][mode] = dict(**meta,training=train)
        predictions[mode] = z
        stats['total_s'] = clock()-begin
        print(mode,stats['total_s'],flush=True)
        (out/'training.json').write_text(json.dumps(stats,indent=2))
        (out/'predictions.json').write_text(json.dumps(predictions))


if __name__=='__main__':
    run()
