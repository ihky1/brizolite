"""Frozen encoders and learned token grounding. All supervision stays at line level."""
from experiments.ray_v181 import (torch, nn, F, np, Path, os, json, clock, save_file, verify,
    download, ThreadPoolExecutor, gc, load_file, restore_parent, hidden)
from experiments.ray182_data import SEEDS, KINDS

WIDTH = 32


class Ground(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU())
        self.mix = nn.GRU(128,64,bidirectional=True,batch_first=True)
        self.token = nn.Linear(128,5)
        self.intent = nn.Linear(256,len(KINDS))

    def forward(self,x,valid):
        h = self.project(x.float())*valid[...,None]
        h = self.mix(h)[0]
        avg = (h*valid[...,None]).sum(1)/valid.sum(1,keepdim=True)
        peak = h.masked_fill(~valid[...,None],-1e4).amax(1)
        tags = self.token(h)
        return (self.intent(torch.cat((avg,peak),1)), tags[:,:,:3],
                tags[:,:,3:].transpose(1,2).masked_fill(~valid[:,None,:],-1e4))


def objective(outputs,y,tags,ptr):
    op,kind,role = outputs
    binding = F.cross_entropy(role.flatten(0,1),ptr.flatten(),ignore_index=-100,reduction='sum')
    return (F.cross_entropy(op,y)+F.cross_entropy(kind.flatten(0,1),tags.flatten())+
            binding/(ptr!=-100).sum().clamp_min(1))


@torch.no_grad()
def encode(lm,items,key):
    ids,indices = zip(*items)
    device = next(lm.parameters()).device
    n = max(map(len,ids))
    pad = 50283 if key=='ettin' else 248044
    x = torch.tensor([v+[pad]*(n-len(v)) for v in ids],device=device)
    mask = (torch.arange(n,device=device)[None,:]<torch.tensor(list(map(len,ids)),device=device)[:,None])
    if key=='ettin':
        h = lm(input_ids=x,attention_mask=mask.long()).last_hidden_state
    else:
        h = hidden(lm,x,mask.long(),False)
    pos = torch.tensor([v+[-1]*(WIDTH-len(v)) for v in indices],device=device)
    return h[torch.arange(len(x),device=device)[:,None],pos.clamp_min(0)],pos>=0


def load_encoder(key,path,device,adapter=None):
    if key=='ettin':
        from transformers import AutoModel
        model = AutoModel.from_pretrained(str(path),local_files_only=True,attn_implementation='eager')
        return model.to(device).eval().requires_grad_(False)
    from transformers import Qwen3_5ForConditionalGeneration
    dtype = torch.bfloat16 if str(device).startswith('cuda') else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,
        dtype=dtype,attn_implementation='sdpa').to(device)
    restore_parent(model,load_file(str(adapter)))
    return model


def train(feat,valid,stages,seed,aux=None):
    torch.manual_seed(seed)
    net = Ground(feat.size(2)).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    rng = np.random.default_rng(seed)
    costs = []
    for stage_id,stage in enumerate(stages):
        # Shuffle whole stories. Every step in the current horizon contributes a label.
        labels = [r for s in stage for r in s]
        x,y,t,p,q = zip(*labels)
        data = [torch.tensor(a,device='cuda') for a in
                (x,y,[v+[-100]*(WIDTH-len(v)) for v in t],list(zip(p,q)))]
        stage_cost = []
        size = len(stage[0])
        assert all(len(s)==size for s in stage)
        for _ in range(3):
            for batch in np.array_split(rng.permutation(len(stage)),32):
                idx = (batch[:,None]*size+np.arange(size)).flatten()
                ids,op,tags,ptr = [a[idx] for a in data]
                outputs = net(feat[ids],valid[ids])
                loss = objective(outputs,op,tags,ptr)
                if aux is not None:
                    loss = loss+aux(stage_id,outputs,ptr)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                stage_cost.append(loss.item())
        costs.append(float(np.mean(stage_cost)))
    return net.eval(),costs


@torch.no_grad()
def measure(lm,net,items,key):
    samples = []
    torch.cuda.reset_peak_memory_stats()
    for j in range(-4,40):
        start = clock()
        out = net(*encode(lm,items[j],key))
        for v in out:
            v.cpu()
        if j>=0:
            samples.append(1000*(clock()-start))
    return dict(samples=samples,ms=np.percentile(samples,[50,95]).tolist(),peak=torch.cuda.max_memory_allocated())


def run(key,out,read,audit,aux=None,control=None,trainer=None):
    start = clock()
    spec = read('models')[key]
    if key=='ettin':
        for name,digest in spec['files'].items():
            verify(Path(key)/name,digest)
    else:
        Path(key).mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda name:download(key,spec,name),spec['files']))
        verify(Path(key+'.safetensors'),audit['parent'][key+'.safetensors'])
    lm = load_encoder(key,key,'cuda',key+'.safetensors')
    torch.cuda.reset_peak_memory_stats()
    stats = dict(device=torch.cuda.get_device_name(),frozen=sum(p.numel() for p in lm.parameters()),
                 train_s={},costs={})
    items = read('ettin' if key=='ettin' else 'qwen')
    stages = read('labels')
    test = audit['train_lines']
    scenes = [[items[i] for i in row] for row in read('bench')]
    begin = clock()
    print('encoding',key,flush=True)
    order = np.argsort([len(x) for x,_ in items])
    dim = 256 if key=='ettin' else 2560
    feat = torch.empty((len(items),WIDTH,dim),dtype=torch.bfloat16,device='cuda')
    valid = torch.empty((len(items),WIDTH),dtype=torch.bool,device='cuda')
    for idx in np.array_split(order,(len(items)+127)//128):
        f,m = encode(lm,[items[i] for i in idx],key)
        feat[idx],valid[idx] = f.bfloat16(),m
    stats.update(encode_s=clock()-begin,encode_peak=torch.cuda.max_memory_allocated())
    for seed in SEEDS:
        torch.cuda.reset_peak_memory_stats()
        begin = clock()
        net,costs = (train if trainer is None else trainer)(feat,valid,stages,seed,aux)
        stats['train_s'][seed] = clock()-begin
        stats['costs'][seed] = costs
        stats['trainable'] = sum(p.numel() for p in net.parameters())
        stats['peak_'+str(seed)] = torch.cuda.max_memory_allocated()
        print(key,seed,costs,flush=True)
        with torch.no_grad():
            raw = [net(x,m) for x,m in zip(feat[test:].split(256),valid[test:].split(256))]
            scores = [torch.cat(a).cpu().numpy() for a in zip(*raw)]
            assert all(np.isfinite(a).all() for a in scores)
            np.savez_compressed(out/f'{key}-{seed}.npz',intent=scores[0],tags=scores[1],roles=scores[2])
        if control is not None:
            control(key,seed,feat[test:],valid[test:],out)
        save_file(net.state_dict(),str(out/f'{key}-{seed}.safetensors'))
        if seed==17:
            stats['timing'] = measure(lm,net,scenes,key)
    stats['total_s'] = clock()-start
    (out/(key+'-training.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    audit = read('data')
    for f,digest in audit['hashes'].items():
        verify(Path(f),digest)
    torch.backends.cuda.enable_cudnn_sdp(False)
    for key in ('ettin','base','know'):
        run(key,out,read,audit)
        gc.collect()
        torch.cuda.empty_cache()
