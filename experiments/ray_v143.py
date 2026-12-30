"""LoRA transfer, matched replay, parent KL and parent-mined negatives."""
from experiments.ray_v142 import (torch,F,np,Path,os,json,hashlib,WEIGHTS,LIMIT,clock,
    load_base,adapt,head,pool,save_file,extract,restore,Comparison,embed,benchmark,unpack)
from safetensors.torch import load_file


def schedule(widths):
    rng = np.random.default_rng(17)
    batches = []
    for w in sorted(set(widths)):
        ids = rng.permutation(np.flatnonzero(np.asarray(widths)==w))
        for i in range(0,len(ids),32//w):
            batches.append((w,ids[i:i+32//w]))
    rng.shuffle(batches)
    return batches


def preservation(z,prior):
    return 4*F.kl_div((z/2).log_softmax(1),(prior/2).softmax(1),reduction='batchmean')


def loss_fn(z,prior,y,soft,weights,keep):
    if z.shape[1]==1:
        loss = F.binary_cross_entropy_with_logits(z.flatten(),y.float())
        z = torch.cat([torch.zeros_like(z),z],1)
        prior = torch.cat([torch.zeros_like(prior),prior],1)
    else:
        correct = F.one_hot(y,z.size(1)).bool()
        hard = prior.masked_fill(correct,-torch.inf).argmax(1)
        gap = z.gather(1,y[:,None])-z.gather(1,hard[:,None])
        ce = F.cross_entropy(z,.5*correct.float()+.5*soft,reduction='none')
        loss = (weights*(ce+.15*F.softplus(.5-gap.flatten()))).mean()
    return loss+.8*preservation(z,prior) if keep else loss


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
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()))
    net = lm.model
    adapt(net)
    clf = head(net,'lora').cuda()
    widths = info['test_width']
    preds = {}
    @torch.no_grad()
    def evaluate(name,k='test',module=None):
        h,z,mask = embed(net,clf,data[k],widths)
        if module is not None:
            z = module(h,z,mask)
        preds[name] = z[mask].tolist()
        meta.setdefault(name,{})['ms'] = benchmark(net,clf,module,data[k],widths)
        print(name,meta[name],clock()-start,flush=True)
    restore(net,clf,'combined.safetensors')
    evaluate('combined','visible')
    params = restore(net,clf,'parent.safetensors')
    evaluate('single')
    module = Comparison(True).cuda()
    module.load_state_dict(load_file('distilled.safetensors'))
    evaluate('distilled',module=module)
    a = np.concatenate([data['train'],data['replay']])
    sizes = info['train_width']+[1]*len(info['binary'])
    idx0 = np.cumsum([0]+sizes)
    assert idx0[-1]==len(a)
    with torch.no_grad():
        parent = clf(extract(net,a)).flatten()
    y = torch.tensor(info['gold']+info['binary'],device='cuda')
    soft = torch.tensor([v for p in info['soft'] for v in p]+[0.]*len(info['binary']),device='cuda')
    weights = torch.tensor(info['weights']+[1.]*len(info['binary']),device='cuda')
    batches = schedule(sizes)
    for name in ('no_kl','preserved'):
        torch.manual_seed(17)
        params = restore(net,clf,'parent.safetensors')
        adapters = [v for k,v in params.items() if k.startswith('net.')]
        opt = torch.optim.AdamW([dict(params=adapters),dict(params=clf.parameters())],fused=True)
        begin = clock()
        for step,(w,idx) in enumerate(batches):
            for g,lr in zip(opt.param_groups,(.000025,.000065)):
                g['lr'] = lr*min(1,(step+1)/15)*(1-.9*step/len(batches))
            opt.zero_grad(set_to_none=True)
            indices = (idx0[idx,None]+np.arange(w)).flatten()
            rows = a[indices]
            lens = (rows!=-1).sum(1)
            x = torch.tensor(rows[:,:lens.max()].clip(min=0),device='cuda',dtype=torch.long)
            z = clf(pool(net,x,torch.tensor(lens-1,device='cuda'),'lora')).view(-1,w)
            loss = loss_fn(z,parent[indices].view(-1,w),y[idx],soft[indices].view(-1,w),
                           weights[idx],name=='preserved')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
        assert torch.isfinite(loss)
        meta[name] = dict(seconds=clock()-begin,steps=len(batches),trainable=sum(v.numel() for v in params.values()))
        save_file({k:v.detach() for k,v in params.items()},out/f'{name}.safetensors')
        evaluate(name)
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    (out/'training.json').write_text(json.dumps(meta,indent=2))
    (out/'predictions.json').write_text(json.dumps(preds,allow_nan=False))


if __name__=='__main__':
    main()
