"""One letter projection for binary and multi-option decisions."""
from experiments.ray_v121 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,clock,
    load_base,adapt,head,save_file,load_file,batches)
MAX = 320


def unpack():
    files = {}
    for name,digest in json.loads(Path('manifest.json').read_text()).items():
        raw = Path(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        files[name.split('.')[0]] = (json.loads(raw) if name.endswith('.json') else
            np.frombuffer(raw,'<i4').reshape(-1,LIMIT if name=='legacy.bin' else MAX))
    return files


def last(net,x,end):
    h = net(input_ids=x,use_cache=False).last_hidden_state
    return h[torch.arange(len(x),device=x.device),end].float()


def aligned(z,width):
    pos = torch.arange(z.size(-1),device=z.device)[None,:]
    valid = pos<width[:,None]
    reverse = (width[:,None]-1-pos).clamp_min(0)
    a = z[:,0].masked_fill(~valid,-1e4)
    b = z[:,1].gather(1,reverse).masked_fill(~valid,-1e4)
    return a,b


def objective(z,width,target):
    a,b = aligned(z,width)
    ce = .5*(F.cross_entropy(a,target)+F.cross_entropy(b,target))
    return ce+.5*(a.softmax(1)-b.softmax(1)).square().sum(1).mean()


@torch.no_grad()
def features(net,a):
    h = torch.empty(len(a),1024,device='cuda')
    for x,end,idx in batches(a,64):
        h[idx] = last(net,x,end)
    return h


def early(net,clf,state):
    params = {'net.'+k:p for k,p in net.named_parameters() if p.requires_grad}
    params.update({'head.'+k:p for k,p in clf.named_parameters()})
    assert params.keys()==state.keys()
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(state[k])


def first_adapter(net,state):
    for i,layer in enumerate(net.layers[-2:]):
        for key in ('q_proj','v_proj'):
            module = getattr(layer.self_attn,key)
            for part in ('up','down'):
                k = f'tail.layers.{i}.self_attn.{key}.{part}.weight'
                getattr(module,part).weight.data.copy_(state[k])


@torch.no_grad()
def timing(net,a,proj):
    times = []
    for i in range(25):
        rows = a[2*i:2*i+2]
        start = clock()
        lens = (rows!=-1).sum(1)
        x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
        scores = last(net,x,torch.tensor(lens-1,device='cuda'))@proj.T
        (scores[0,:2]+scores[1,:2].flip(0)).softmax(0).cpu()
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
    tok,lm = load_base('base','cuda')
    net = lm.model
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()))
    preds = {}
    proj = lm.lm_head.weight[info['letters']].float()
    yn = lm.lm_head.weight[[tok.encode(c,add_special_tokens=False)[0] for c in ('Yes','No')]].float()
    @torch.no_grad()
    def native(name):
        h = features(net,data['eval'])
        z = (h@proj.T).view(-1,2,6)
        a,b = aligned(z,torch.tensor(info['widths'],device='cuda'))
        preds[name] = ((a+b)/2).tolist()
        preds[name+'_one'] = a.tolist()
        preds[name+'_reverse'] = b.tolist()
        if name=='qwen':
            # Greedy first generated token, including all non-letter tokens.
            ids = torch.cat([lm.lm_head(t.to(lm.dtype)).argmax(1) for t in h[::2].split(64)])
            preds['greedy_ids'] = ids.tolist()
        meta[name+'_ms'] = timing(net,data['eval'],proj)
        print(name,clock()-start,flush=True)
    native('qwen')
    preds['qwen_verify'] = (features(net,data['legacy'])@(yn[0]-yn[1])).tolist()
    adapt(net)
    clf = head(net,'lora').cuda()
    adapters = {k:p for k,p in net.named_parameters() if p.requires_grad}
    initial = {k:p.detach().clone() for k,p in adapters.items()}
    old = {}
    for path in Path('.').glob('lora-*.safetensors'):
        old.update(load_file(str(path)))
    first_adapter(net,old)
    h = features(net,data['legacy'])
    preds['nova12'] = F.linear(h,old['read.weight'].cuda(),old['read.bias'].cuda()).flatten().tolist()
    for name,file in [('nova121','early'),('nova143','parent')]:
        early(net,clf,load_file(file+'.safetensors'))
        with torch.no_grad():
            h = features(net,data['legacy'])
            preds[name] = clf(F.layer_norm(h,(1024,))).flatten().tolist()
        print(name,clock()-start,flush=True)
    native('adapted_letters')
    with torch.no_grad():
        for k,p in adapters.items():
            p.copy_(initial[k])
    a = data['train'].reshape(-1,2,MAX)
    widths = torch.tensor([len(t) for t in info['targets']],device='cuda')
    target = torch.tensor([t+[0.]*(6-len(t)) for t in info['targets']],device='cuda')
    order = np.random.default_rng(17).permutation(len(a)).reshape(-1,16)
    opt = torch.optim.AdamW(adapters.values(),lr=.00004,fused=True)
    begin = clock()
    for step,idx in enumerate(order):
        opt.param_groups[0]['lr'] = .00004*min(1,(step+1)/10)*(1-.9*step/len(order))
        rows = a[idx].reshape(-1,MAX)
        lens = (rows!=-1).sum(1)
        x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        z = (last(net,x,torch.tensor(lens-1,device='cuda'))@proj.T).view(-1,2,6)
        loss = objective(z,widths[idx],target[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapters.values(),1.)
        opt.step()
    assert torch.isfinite(loss)
    meta.update(train_s=clock()-begin,steps=len(order),trainable=sum(v.numel() for v in adapters.values()))
    save_file({k:v.detach() for k,v in adapters.items()},out/'unified.safetensors')
    native('nova144')
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
