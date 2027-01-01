"""Frozen Nova-16 plus a bounded correction trained on decisions and replay."""
from safetensors.torch import load_file
from experiments.ray_v16 import (torch,F,np,Path,os,json,clock,load_base,save_file,
    last,Corpus,restore,verify,fetch,ThreadPoolExecutor,gc,measure,temperatures)

MODES = ('gold','distill','protect','combined')


def correction(dim):
    nn = torch.nn
    head = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),
                         nn.Linear(256,6),nn.Hardtanh(-2.,2.))
    nn.init.zeros_(head[-2].weight)
    nn.init.zeros_(head[-2].bias)
    return head


def objective(base,delta,labels,soft,mode):
    z = base+delta
    hard = F.cross_entropy(z,labels,reduction='none')
    if mode in ('distill','combined'):
        kd = -(soft*F.log_softmax(z/2,1)).sum(1)*4
        hard = torch.where(soft.sum(1)>0,.65*hard+.35*kd,hard)
    if mode in ('protect','combined'):
        valid = base.argmax(1)==labels
        ref = F.log_softmax(base,1)
        kl = (ref.exp()*(ref-F.log_softmax(z,1))).sum(1)
        hard = hard+2*valid*kl
    return hard.mean()


def fit(h,z,y,soft,mode,out):
    torch.manual_seed(17)
    head = correction(h.shape[1]).to(h.device)
    opt = torch.optim.AdamW(head.parameters(),lr=0.0003)
    start = clock()
    for epoch in range(3):
        for idx in torch.randperm(len(y),device=h.device).split(512):
            opt.zero_grad(set_to_none=True)
            loss = objective(z[idx],head(h[idx].float()),y[idx],soft[idx],mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            opt.step()
    assert torch.isfinite(loss)
    save_file(head.state_dict(),str(out/(mode+'.safetensors')))
    print(mode,clock()-start,flush=True)
    return head.eval(),clock()-start


@torch.no_grad()
def extract(lm,proj,corpus,count,teacher=False):
    begin = clock()
    dim = 6 if teacher else proj.size(1)
    h = torch.empty((count,dim),device='cuda',dtype=torch.float32 if teacher else torch.bfloat16)
    order = np.argsort(corpus.lengths[:count])
    for step,idx in enumerate(np.array_split(order,(count+127)//128)):
        v = last(lm.model,*corpus.batch(idx))
        h[idx] = v@proj.T if teacher else v.bfloat16()
        if step%100==0:
            print('8B' if teacher else '4B',step,clock()-begin,flush=True)
    return h,clock()-begin


def run():
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=False)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    for name,digest in read('data')['hashes'].items():
        verify(Path(name),digest)
    verify(Path('ray4B.safetensors'),read('checksums')['ray4B.safetensors'])
    info = read('meta')
    corpus = Corpus(np.fromfile('direct.bin',dtype='<i4'),info['lengths'])
    n,c,t = info['splits']
    tn = info['teacher_n']
    assert len(info['labels'])==n+c and len(corpus.lengths)==n+c+t
    spec = {'8B':read('teacher'),'4B':read('models')['4B']}
    widths = torch.tensor(info['widths'],device='cuda')
    mask = torch.arange(6,device='cuda')[None]>=widths[:,None]
    y = torch.tensor(info['labels'],device='cuda')
    stats = dict(device=torch.cuda.get_device_name(),arms={})
    begin = clock()
    with ThreadPoolExecutor(5) as pool:
        jobs = {}
        for size in spec:
            Path(size).mkdir()
            jobs[size] = [pool.submit(fetch,size,spec[size],name) for name in spec[size]['files']]
        for size in spec:
            for job in jobs[size]:
                job.result()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            _,lm = load_base(size,'cuda')
            proj = lm.lm_head.weight[info['ids']].float()
            stats[size] = sum(p.numel() for p in lm.parameters())
            if size=='8B':
                logits,stats['teacher_s'] = extract(lm,proj,corpus,tn,True)
                logits.masked_fill_(mask[:tn],-1e4)
                stats['teacher_correct'] = int((logits.argmax(1)==y[:tn]).sum())
                soft = torch.zeros(n,6,device='cuda')
                soft[:tn] = (logits/2).softmax(1)
                stats['teacher_peak'] = torch.cuda.max_memory_allocated()
                del lm,proj,logits
    restore(lm.model,'ray4B.safetensors')
    h,stats['features_s'] = extract(lm,proj,corpus,n)
    z = (h.float()@proj.T).masked_fill(mask[:n],-1e4)
    predictions = {}
    for mode in MODES:
        head,seconds = fit(h,z,y[:n],soft,mode,out)
        stats['arms'][mode] = dict(seconds=seconds)
    stats['trainable'] = sum(p.numel() for p in head.parameters())
    stats['student_peak'] = torch.cuda.max_memory_allocated()
    del h,z,y,soft,mask,widths
    gc.collect()
    torch.cuda.empty_cache()
    for mode,model in [('nova16',None),('combined',head)]:
        meta,raw = measure(lm,proj,corpus,info,model)
        stats['arms'].setdefault(mode,{}).update(meta)
        predictions[mode] = raw
    # Matched frozen features for all ablations, including near-tie cases.
    with torch.no_grad():
        hidden = extract_slice(lm,corpus,n,c+t,proj)
        for mode in MODES:
            head.load_state_dict(load_file(str(out/(mode+'.safetensors'))))
            raw = hidden@proj.T+head(hidden)
            cal = raw[:c].masked_fill(torch.arange(6,device='cuda')[None]>=torch.tensor(info['widths'][n:n+c],device='cuda')[:,None],-1e4)
            stats['arms'][mode]['temperature'] = temperatures(cal,torch.tensor(info['labels'][n:],device='cuda'))
            predictions[mode] = raw[c:].tolist()
        predictions['nova16'] = (hidden[c:]@proj.T).tolist()
    stats['total_s'] = clock()-begin
    (out/'training.json').write_text(json.dumps(stats,indent=2))
    (out/'predictions.json').write_text(json.dumps(predictions))


def extract_slice(lm,corpus,start,count,proj):
    h = torch.empty((count,proj.shape[1]),device='cuda')
    for idx in np.array_split(np.argsort(corpus.lengths[start:]),(count+47)//48):
        h[idx] = last(lm.model,*corpus.batch(start+idx))
    return h



if __name__=='__main__':
    run()
