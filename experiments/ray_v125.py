"""Task-isolated updates on the frozen Nova-12.4 foundation."""
from experiments.ray_v124 import (torch, nn, F, np, Path, os, json, hashlib, WEIGHTS,
    LIMIT, clock, load_base, adapt, head, pool, batches, timing, load_file, save_file, Simulator,
    Adaptive, rollout, action_tensor)
from experiments.ray125_memory import train_writer


@torch.no_grad()
def extract(net,a):
    h = torch.empty(len(a),1024,device='cuda')
    for ids,pos,idx in batches(a,64):
        h[idx] = pool(net,ids,pos,'lora')
    return h


def train_prism(sim,clf,states,actions,targets):
    # All four candidate edits compete for the observed successor.
    opt = torch.optim.AdamW(sim.parameters(),lr=.00025)
    for epoch in range(10):
        for i in torch.randperm(len(states),device='cuda').split(64):
            opt.zero_grad()
            x = states[i]
            a = actions[i]
            proposed,_ = sim(x[:,:-1].reshape(-1,1024))
            costs = (proposed-x[:,1:].reshape(-1,1,1024)).square().mean(-1)
            seq = rollout(sim,x[:,0],a)
            loss = (F.cross_entropy(-32*costs,a.flatten())+
                    F.smooth_l1_loss(seq,x[:,1:])+
                    .5*F.binary_cross_entropy_with_logits(clf(seq).squeeze(-1),targets[i]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sim.parameters(),1.)
            opt.step()
    assert torch.isfinite(loss)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True)
    with open('base/model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==WEIGHTS
    _,lm = load_base('base','cuda')
    start = clock()
    meta = dict(device=torch.cuda.get_device_name(),base=sum(p.numel() for p in lm.parameters()))
    net = lm.model
    adapt(net)
    clf = head(net,'lora').cuda()
    adapters = {k:v for k,v in net.named_parameters() if v.requires_grad}
    params = {**{'net.'+k:v for k,v in adapters.items()},**{'head.'+k:v for k,v in clf.named_parameters()}}
    data = {}
    manifest = json.loads(Path('manifest.json').read_text())
    for k,item in manifest.items():
        blob = Path(k+'.bin').read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['tokens_sha256']
        data[k] = np.frombuffer(blob,'<i4').reshape(-1,LIMIT)
    rng = np.random.default_rng(17)
    parent = load_file('adaptive.safetensors')
    assert parent.keys()==params.keys()
    sim = Simulator().cuda()
    sim.load_state_dict(load_file('future.safetensors'))
    gate = nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,1)).cuda()
    gate.load_state_dict(load_file('gate.safetensors'))
    generic = Adaptive(clf,sim,gate,'adaptive').eval()
    def reset():
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(parent[k])
    reset()
    results = dict(parent={},specialist={},memory={})
    meta['arms'] = {}
    tasks = ('bank','boolq','rte','science')
    with torch.no_grad():
        for k in (*tasks,'transfer','fresh','probe'):
            h = extract(net,data[k])
            results['parent'][k] = generic(h).flatten().tolist()
            if k=='probe':
                probe = h.view(-1,11,1024)
        meta['parent_ms'] = timing(net,generic,'lora',np.concatenate([data[t] for t in tasks]).reshape(4,160,LIMIT).transpose(1,0,2).reshape(-1,LIMIT))
    for k in tasks:
        torch.manual_seed(17)
        reset()
        a = data[k+'_train']
        raw = Path(k+'_train.y').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==manifest[k+'_train']['labels_sha256']
        y = torch.tensor(list(raw),device='cuda',dtype=torch.float32)
        x = torch.tensor(a.clip(min=0),device='cuda',dtype=torch.long)
        lengths = (a!=-1).sum(1)
        pos = torch.tensor(lengths-1,device='cuda')
        opt = torch.optim.AdamW([dict(params=adapters.values(),lr=.000055),dict(params=clf.parameters(),lr=.0003)],fused=True)
        begin = clock()
        steps = 0
        for epoch in range(2):
            for idx in rng.permutation(len(a)).reshape(-1,32):
                opt.zero_grad(set_to_none=True)
                h = pool(net,x[idx,:lengths[idx].max()],pos[idx],'lora')
                loss = F.binary_cross_entropy_with_logits(clf(h).flatten(),y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                opt.step()
                steps += 1
        assert torch.isfinite(loss)
        info = dict(seconds=clock()-begin,steps=steps,trainable=sum(v.numel() for v in params.values()))
        save_file({n:p.detach() for n,p in params.items()},out/f'{k}.safetensors')
        with torch.no_grad():
            results['specialist'][k] = clf(extract(net,data[k])).flatten().tolist()
            info['ms'] = timing(net,clf,'lora',np.tile(data[k],(2,1)))
        meta['arms'][k] = info
        print(k,info,flush=True)
    reset()
    # Restore the generic path before training the independent world modules.
    with torch.no_grad():
        for k in ('transfer','fresh'):
            results['memory'][k] = generic(extract(net,data[k])).flatten().tolist()
    begin = clock()
    writer = train_writer()
    save_file(writer.state_dict(),out/'writer.safetensors')
    meta['writer'] = dict(seconds=clock()-begin,trainable=sum(p.numel() for p in writer.parameters()))
    clf.requires_grad_(False)
    begin = clock()
    states = extract(net,data['world']).view(-1,6,1024)
    acts = action_tensor('world')
    targets = torch.tensor(list(Path('world.y').read_bytes()),device='cuda',dtype=torch.float32).view(-1,5)
    test = action_tensor('probe')
    for name in ('before','after'):
        if name=='after':
            train_prism(sim,clf,states,acts,targets)
            save_file(sim.state_dict(),out/'prism.safetensors')
        with torch.no_grad():
            for shift in range(4):
                z = clf(rollout(sim,probe[:,0],(test+shift)%4))
                results['memory'][name+str(shift)] = z.flatten().tolist()
            pred,_ = sim(probe[:,:5].reshape(-1,1024))
            cost = (pred-probe[:,1:6].reshape(-1,1,1024)).square().mean(-1)
            results['memory'][name+'_slot'] = cost.argmin(1).tolist()
    meta['prism'] = dict(seconds=clock()-begin,trainable=sum(p.numel() for p in sim.parameters()))
    meta.update(seconds=clock()-start,peak=torch.cuda.max_memory_allocated())
    for name,obj in dict(**results,training=meta).items():
        (out/f'{name}.json').write_text(json.dumps(obj,allow_nan=False,indent=2))


if __name__=='__main__':
    main()
