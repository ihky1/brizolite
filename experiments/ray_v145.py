"""Permutation training and context-free logit calibration."""
from experiments.ray_v144 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,clock,
    load_base,adapt,save_file,load_file,unpack,last,features,aligned)


def schedule(groups):
    rng = np.random.default_rng(17)
    batches = []
    for kind,n in sorted(set((k,n) for k,i,n in groups)):
        starts = rng.permutation([i for k,i,w in groups if (k,w)==(kind,n)])
        size = 32//n
        for i in range(0,len(starts),size):
            batches.append((kind,(starts[i:i+size,None]+np.arange(n)).flatten()))
    rng.shuffle(batches)
    return batches


def objective(z,targets,contrast):
    loss = F.cross_entropy(z,targets)
    if contrast:
        # Fixed pair order: No then Yes, both option permutations.
        scores = z[:,:2].reshape(-1,2,2,2)
        gaps = scores[...,1]-scores[...,0]
        margin = (gaps[:,:,0]-gaps[:,:,1])/2
        loss = loss+.25*F.softplus(1-margin[:,1]+margin[:,0]).mean()
    return loss


def variants(z,widths):
    a,b = aligned(z[:,0],widths)
    c,d = aligned(z[:,1],widths)
    a_cal,b_cal = a-.5*c,b-.5*d
    return dict(one=a,reverse=b,raw=(a+b)/2,cal_one=a_cal,cal_reverse=b_cal,
                calibrated=(a_cal+b_cal)/2)


@torch.no_grad()
def timing(net,a,proj,n):
    times = []
    for i in range(25):
        rows = a[4*i:4*i+n]
        start = clock()
        lens = (rows!=-1).sum(1)
        x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
        scores = last(net,x,torch.tensor(lens-1,device='cuda'))@proj[:2].T
        z = scores[0] if n==1 else (scores[0]+scores[1].flip(0))/2
        if n==4:
            z = z-.25*(scores[2]+scores[3].flip(0))
        z.softmax(0).cpu()
        times.append(1000*(clock()-start))
    return np.percentile(times[5:],[50,95]).tolist()


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    data = unpack()
    info = data['meta']
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    start = clock()
    _,lm = load_base('base','cuda')
    net = lm.model
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()))
    preds = {}
    proj = lm.lm_head.weight[info['letters']].float()
    @torch.no_grad()
    def evaluate(name,n):
        h = features(net,data['eval'][:4*n])
        z = (h@proj[:6].T).view(n,2,2,6)
        result = variants(z,torch.tensor(info['widths'][:n],device='cuda'))
        preds[name] = {k:v.tolist() for k,v in result.items()}
        print(name,clock()-start,flush=True)
    evaluate('qwen',320)
    adapt(net)
    adapters = {k:p for k,p in net.named_parameters() if p.requires_grad}
    state = load_file('parent.safetensors')
    assert set(state)==set(adapters)
    net.load_state_dict(state,strict=False)
    evaluate('nova144',320)
    target = torch.tensor([t+[0.]*(4-len(t)) for t in info['targets']],device='cuda')
    ids = torch.tensor([t+[-1]*(4-len(t)) for t in info['ids']],device='cuda')
    order = schedule(info['groups'])
    opt = torch.optim.AdamW(adapters.values(),lr=.00003,fused=True)
    begin = clock()
    for step,(kind,idx) in enumerate(order):
        opt.param_groups[0]['lr'] = .00003*min(1,(step+1)/8)*(1-.9*step/len(order))
        rows = data['train'][idx]
        lens = (rows!=-1).sum(1)
        x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        logits = last(net,x,torch.tensor(lens-1,device='cuda'))@proj.T
        keys = ids[idx]
        z = logits.gather(1,keys.clamp_min(0)).masked_fill(keys<0,-1e4)
        loss = objective(z,target[idx],kind=='contrast')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapters.values(),1.)
        opt.step()
    assert torch.isfinite(loss)
    meta.update(train_s=clock()-begin,steps=len(order),trainable=sum(v.numel() for v in adapters.values()))
    save_file({k:v.detach() for k,v in adapters.items()},out/'balanced.safetensors')
    evaluate('nova145',len(info['widths']))
    meta['ms'] = {str(n):timing(net,data['eval'],proj,n) for n in (1,2,4)}
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
