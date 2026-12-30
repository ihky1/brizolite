"""Hypothesis training. A teacher writes slot-preserving paraphrases for the adapter."""
from experiments.ray_v15 import (torch,Path,json,np,os,WEIGHTS,hashlib,clock,load_base,adapt,
    merge,Corpus,cache,scorer,load_file,save_file,classify,fit_head,benchmark,last,
    batches,row_ids,decision_loss,F,gc)
from experiments.ray142_teacher import fetch,REV
from experiments.ray151_format import hypothesis
from transformers import AutoTokenizer,AutoModelForCausalLM


def corpus(seqs):
    return Corpus(np.asarray([x for s in seqs for x in s],dtype='<i4'),list(map(len,seqs)))


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name.split('.')[0]] = json.loads(raw) if name.endswith('.json') else np.frombuffer(raw,'<i4')
    info = files['meta']
    files['hyp'] = Corpus(files['hyp'],info.pop('lengths'))
    n,c,t,p = info['splits']
    assert sum(info['widths'][:n])==1000000 and len(info['labels'])==n+c
    assert len(files['hyp'].lengths)==sum(info['widths'])
    assert len(files['direct'])==p and len(files['compat'])==2*p
    info['splits'] = [n,c,t+p]
    return files


@torch.no_grad()
def generate(seed,out):
    begin = clock()
    root = Path('teacher')
    fetch(root)
    tok = AutoTokenizer.from_pretrained(root,padding_side='left',local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    predicates = sorted(set(hypothesis('',q,'PERSON').split('Statement: ')[1].split('\n')[0]
                            for _,q,_,_ in seed))
    variants = {p:[] for p in predicates}
    prompts = [(p,style) for p in predicates for style in ('simple','formal','everyday','concise')]
    for i in range(0,len(prompts),32):
        chunk = prompts[i:i+32]
        texts = [tok.apply_chat_template([dict(role='user',content=
            f'Rephrase in {style} English. Preserve the meaning and negation. Start with PERSON. '
            f'Output only one short sentence. Example: PERSON ran. -> PERSON went running. Input: {p}')],
            tokenize=False,add_generation_prompt=True) for p,style in chunk]
        batch = tok(texts,add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        ids = model.generate(**batch,max_new_tokens=24,do_sample=False)
        for (p,_),s in zip(chunk,tok.batch_decode(ids[:,batch.input_ids.shape[1]:],skip_special_tokens=True)):
            s = s.strip().strip('"')
            if (s.startswith('PERSON ') and s.count('PERSON')==1 and s.endswith('.') and
                    '\n' not in s and s!=p and s not in variants[p]):
                variants[p].append(s)
    pairs = []
    rng = np.random.default_rng(17)
    for d,q,a,b in seed:
        p = hypothesis('',q,'PERSON').split('Statement: ')[1].split('\n')[0]
        if variants[p]:
            claim = str(rng.choice(variants[p])).replace('PERSON','{answer}')
            pairs.append([hypothesis(d,claim,o) for o in (a,b)])
    meta = dict(revision=REV,seconds=clock()-begin,variants=variants,pairs=len(pairs))
    (out/'teacher.json').write_text(json.dumps(meta,indent=2))
    print('teacher pairs',len(pairs),meta['seconds'],flush=True)
    return pairs


def tune(net,proj,hyp,extra,widths,start,target,out):
    params = {k:p for k,p in net.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(),lr=2e-5,fused=True)
    n = 16384
    plan = batches(widths[:n],hyp.lengths[start[:n]],17,32)
    jobs = [(hyp,row_ids('compat',ix,w,start),target[ix,:w]) for w,ix in plan]
    if extra:
        for i in range(0,len(extra.lengths),64):
            idx = np.arange(i,min(i+64,len(extra.lengths)))
            jobs.append((extra,idx,target.new_tensor([[1.,0.]]).repeat(len(idx)//2,1)))
    np.random.default_rng(17).shuffle(jobs)
    begin = clock()
    for step,(data,idx,y) in enumerate(jobs):
        opt.param_groups[0]['lr'] = 2e-5*min(1,(step+1)/25)*(1-.9*step/len(jobs))
        opt.zero_grad(set_to_none=True)
        x,end = data.batch(idx)
        z = classify('compat',last(net,x,end),proj).reshape_as(y)
        loss = decision_loss(z,y,torch.ones_like(y[:,0]),True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        if step%100==0:
            print('adapter',step,len(jobs),clock()-begin,flush=True)
    save_file({k:p.detach() for k,p in params.items()},out/'foundation.safetensors')
    return dict(trainable=sum(p.numel() for p in params.values()),steps=len(jobs),seconds=clock()-begin)


@torch.no_grad()
def baseline(net,proj,files):
    preds = {}
    for mode in ('direct','compat'):
        model = scorer(mode).cuda()
        model.load_state_dict(load_file(mode+'.safetensors'))
        h = cache(net,corpus(files[mode]),mode)
        preds[mode] = classify(mode,h.float(),proj,model)[:,:2].reshape(-1,2).tolist()
    return preds


def main():
    torch.set_num_threads(5)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    files = unpack()
    info = files['meta']
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    begin = clock()
    if Path('reviewed.json').exists():
        from experiments.ray151_audit import audit
        raw = Path('reviewed.json').read_bytes()
        pairs,counts = audit(files['seed'],raw)
        assert len(pairs)==865
        (out/'teacher.json').write_bytes(raw)
        (out/'review.json').write_text(json.dumps(dict(counts=counts,retained=len(pairs))))
        print('reviewed',counts,flush=True)
    else:
        pairs = generate(files['seed'],out)
    gc.collect()
    torch.cuda.empty_cache()
    tok,lm = load_base('base','cuda')
    net = lm.model
    proj = lm.lm_head.weight[info['ids']].float()
    extra = corpus([tok.apply_chat_template([dict(role='user',content=s)],add_generation_prompt=True,
                    enable_thinking=False,tokenize=True) for pair in pairs for s in pair]) if pairs else None
    adapt(net)
    state = load_file('parent.safetensors')
    assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state,strict=False)
    from copy import deepcopy
    parent = deepcopy(net)
    merge(parent)
    preds = baseline(parent,proj,files)
    del parent
    widths = np.array(info['widths'])
    start = np.cumsum(widths)-widths
    n,c,t = info['splits']
    target = F.one_hot(torch.tensor(info['labels'][:n],device='cuda'),6).float()
    meta = dict(base=sum(p.numel() for p in lm.parameters() if not p.requires_grad),
                device=torch.cuda.get_device_name(),pairs=len(pairs))
    if Path('resume.safetensors').exists():
        restored = load_file('resume.safetensors')
        assert restored.keys()==state.keys()
        assert all(torch.isfinite(v).all() for v in restored.values())
        net.load_state_dict(restored,strict=False)
        (out/'foundation.safetensors').write_bytes(Path('resume.safetensors').read_bytes())
        meta['adapter'] = dict(trainable=sum(v.numel() for v in restored.values()),steps=542,
                               seconds=None,resumed=True)
    else:
        meta['adapter'] = tune(net,proj,files['hyp'],extra,widths,start,target,out)
    merge(net)
    mark = clock()
    h = cache(net,files['hyp'],'hyp')
    meta['cache_s'] = clock()-mark
    model,stats,preds['hyp'] = fit_head('compat',h,proj,info,widths,start,target,torch.ones(n,device='cuda'),out)
    stats['ms'] = benchmark(net,model,'compat',files['hyp'],proj,widths,start,n+c)
    meta.update(compat=stats,seconds=clock()-begin,peak=torch.cuda.max_memory_allocated())
    print(meta,flush=True)
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
