"""Matched Qwen3 scaling. Test labels stay on the host."""
from concurrent.futures import ThreadPoolExecutor
import gc
import requests
from experiments.ray_v15 import (torch,F,np,Path,os,json,hashlib,clock,load_base,
    adapt,save_file,load_file,last,Corpus,batches,merge,scorer,temperatures)


def fetch(size,spec,name):
    path = Path(size)/name
    url = f"https://huggingface.co/Qwen/Qwen3-{size}/resolve/{spec['revision']}/{name}"
    if name.startswith('tokenizer'):
        path.symlink_to(Path('../base')/name)
        return
    offset = 0
    for attempt in range(3):
        try:
            with requests.get(url,stream=True,timeout=(15,45),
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


def verify(path,digest):
    with path.open('rb') as f:
        if len(digest)==64:
            actual = hashlib.file_digest(f,'sha256').hexdigest()
        else:
            actual = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode()+f.read()).hexdigest()
    if actual!=digest:
        raise ValueError(str(path))


def restore(net,path):
    adapt(net)
    state = load_file(str(path))
    assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state,strict=False)
    merge(net)


def fit(net,proj,corpus,info,path):
    n = info['splits'][0]
    torch.manual_seed(17)
    torch.cuda.reset_peak_memory_stats()
    adapt(net)
    params = {k:p for k,p in net.named_parameters() if p.requires_grad}
    plan = batches(np.array(info['widths'][:n]),corpus.lengths[:n],17,32)
    y = torch.tensor(info['labels'][:n],device='cuda')
    opt = torch.optim.AdamW(params.values(),lr=3e-5,fused=True)
    start = clock()
    for i,(w,idx) in enumerate(plan):
        opt.param_groups[0]['lr'] = 3e-5*min(1,(i+1)/25)*(1-.9*i/len(plan))
        opt.zero_grad(set_to_none=True)
        x,end = corpus.batch(idx)
        z = last(net,x,end)@proj[:w].T
        loss = F.cross_entropy(z,y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        if i%64==0:
            print(path,i,clock()-start,flush=True)
    seconds = clock()-start
    peak = torch.cuda.max_memory_allocated()
    save_file({k:p.detach() for k,p in params.items()},str(path))
    merge(net)
    return dict(trainable=sum(p.numel() for p in params.values()),steps=len(plan),
                seconds=seconds,peak_bytes=peak)


@torch.no_grad()
def measure(lm,proj,corpus,info,head=None):
    n,c,t = info['splits']
    def forward(x,end):
        h = last(lm.model,x,end)
        z = h@proj.T
        return z if head is None else z+head(h)
    data = dict(parameters=sum(p.numel() for p in lm.parameters())+
                (sum(p.numel() for p in head.parameters()) if head is not None else 0))
    for b,count in [(1,64),(8,16)]:
        gc.collect()
        torch.cuda.empty_cache()
        rng = np.random.default_rng(17)
        times = []
        for i in range(-5,count):
            idx = n+c+80*((np.arange(b)+b*i)%32)+rng.integers(80,size=b)
            x,end = corpus.batch(idx)
            widths = torch.tensor([info['widths'][j] for j in idx],device='cuda')
            mask = torch.arange(6,device='cuda')[None]>=widths[:,None]
            if i==0:
                torch.cuda.reset_peak_memory_stats()
            start = clock()
            forward(x,end).masked_fill(mask,-torch.inf).argmax(1).cpu()
            if i>=0:
                times.append(1000*(clock()-start))
        data[f'b{b}'] = dict(ms=np.percentile(times,[50,95]).tolist(),
                            peak_bytes=torch.cuda.max_memory_allocated(),samples_ms=times)
    logits = torch.empty((c+t,6),device='cuda')
    for idx in np.array_split(np.argsort(corpus.lengths[n:]),(c+t+47)//48):
        logits[idx] = forward(*corpus.batch(n+idx))
    assert torch.isfinite(logits).all()
    widths = torch.tensor(info['widths'][n:n+c],device='cuda')
    cal = logits[:c].masked_fill(torch.arange(6,device='cuda')[None]>=widths[:,None],-1e5)
    data['temperature'] = temperatures(cal,torch.tensor(info['labels'][n:],device='cuda'))
    return data,logits[c:].tolist()


def run():
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(exist_ok=False,parents=True)
    spec = json.loads(Path('models.json').read_text())
    for name,digest in spec['0.6B']['files'].items():
        verify(Path('base')/name,digest)
    for name,digest in json.loads(Path('data.json').read_text())['hashes'].items():
        verify(Path(name),digest)
    info = json.loads(Path('meta.json').read_text())
    corpus = Corpus(np.fromfile('direct.bin',dtype='<i4'),info['lengths'])
    results = dict(device=torch.cuda.get_device_name(),arms={})
    with ThreadPoolExecutor(4) as pool:
        jobs = {}
        for size in ('1.7B','4B'):
            Path(size).mkdir()
            jobs[size] = [pool.submit(fetch,size,spec[size],name) for name in spec[size]['files']]
        for size in ('0.6B','1.7B','4B','nova15'):
            for job in jobs.get(size,[]):
                job.result()
            gc.collect()
            torch.cuda.empty_cache()
            _,lm = load_base(size if size in jobs else 'base','cuda')
            proj = lm.lm_head.weight[info['ids']].float()
            head = None
            for arm in (['nova15'] if size=='nova15' else ['base'+size,'ray'+size]):
                print(arm,flush=True)
                train = None
                if arm=='nova15':
                    restore(lm.model,'foundation.safetensors')
                    head = scorer('direct')
                    head.load_state_dict(load_file('direct.safetensors'))
                    head.cuda().eval()
                elif arm.startswith('ray'):
                    train = fit(lm.model,proj,corpus,info,out/(arm+'.safetensors'))
                metrics,z = measure(lm,proj,corpus,info,head)
                results['arms'][arm] = dict(**metrics,training=train)
                (out/(arm+'.json')).write_text(json.dumps(z))
                (out/'training.json').write_text(json.dumps(results,indent=2))
            del lm,proj,head


if __name__=='__main__':
    run()
