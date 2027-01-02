"""Frozen Pulsar-18 with recurrent entity slots and optional Prism Nano-0.11 targets."""
from experiments.ray_v18 import (torch, nn, F, np, Path, os, json, clock, save_file, verify,
    download, ThreadPoolExecutor, gc, Decision, batch, temperatures, load_file, install,
    chunks, hidden, decide, sys)
from experiments.ray181_format import events
from experiments.prism07_model import Dynamics

SEEDS = (17,29,43)


class Tracker(nn.Module):
    def __init__(self,dim=2560):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,384),nn.GELU())
        self.cell = nn.GRUCell(96,96)
        self.value = nn.Linear(96,8)
        self.roles = nn.Linear(384,8)
        self.predict = nn.Linear(96,256)
        self.query = nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,128),nn.GELU())
        self.output = nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,10))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,lines,lengths,h,prior):
        # Each line is read causally, before any future actions or question.
        inp = self.project(lines.float()).reshape(len(h),lines.size(1),4,96)
        slots = inp.new_zeros(len(h),4,96)
        history = []
        for j,x in enumerate(inp.unbind(1)):
            update = self.cell(x.flatten(0,1),slots.flatten(0,1)).reshape_as(slots)
            slots = torch.where((lengths>j)[:,None,None],update,slots)
            history.append(slots)
        states = torch.stack(history,1)
        features = torch.cat((slots.flatten(1),self.query(h.float())),1)
        z = prior+self.output(features).clamp(-4,4)
        roles = self.roles(states[:,1:].flatten(2)).reshape(len(h),-1,2,4)
        return z,self.value(states),roles,states


def objective(net,inputs,y,gold,actions,target):
    z,v,roles,states = net(*inputs)
    ce = F.cross_entropy(z,y)
    binding = F.cross_entropy(roles[:,:3].reshape(-1,4),actions[:,:,1:].reshape(-1))
    trace = F.cross_entropy(v[:,:4].reshape(-1,8),gold.reshape(-1))
    p = z.softmax(1).reshape(-1,2,10)
    mean = p.mean(1,keepdim=True)
    js = (p*(p.clamp_min(1e-12).log()-mean.clamp_min(1e-12).log())).sum(-1).mean()
    total = ce+.35*trace+.15*binding+.25*js
    if target is not None:
        pred = net.predict(states[:,1:4])
        total = total+.5*(1-F.cosine_similarity(pred,target,dim=-1)).mean()
    return total


@torch.no_grad()
def prism_targets(gold,acts):
    weights = load_file('prism.safetensors')
    model = Dynamics('jepa',weights['bank'])
    model.load_state_dict(weights)
    model.to(gold.device).eval()
    # Gold pre-state and action, one independent prediction per transition.
    samples = gold[:,:-1].reshape(-1,4)
    commands = acts.reshape(-1,1,3)
    preds = torch.cat([model(x,a)[0][:,0] for x,a in zip(samples.split(512),commands.split(512))])
    logits = preds@model.bank.T
    acc = float((logits.argmax(-1)==gold[:,1:].reshape(-1,4)).float().mean())
    return preds.reshape(len(gold),3,4,256),acc


def restore_parent(lm,state):
    params = install(lm)
    head = Decision(lm.lm_head.weight.size(1)).to(lm.lm_head.weight.device)
    head.load_state_dict({k:state['head.'+k] for k in head.state_dict()})
    assert set(state)==set(params)|{'head.'+k for k in head.state_dict()}
    with torch.no_grad():
        for key,p in params.items():
            p.copy_(state[key])
    lm.eval().requires_grad_(False)
    return head.eval().requires_grad_(False)


def gather(h,m,markers):
    lengths = torch.tensor([len(row) for row in markers],device=h.device)
    positions = torch.tensor([row+[row[-1]]*(7-len(row)) for row in markers],device=h.device)
    positions += (m.size(1)-m.sum(1))[:,None]
    return h[torch.arange(len(h),device=h.device)[:,None],positions],lengths


@torch.no_grad()
def capture(lm,head,weight,ids,kind,width,idx):
    x,m = batch(ids,idx)
    h = hidden(lm,x,m,False)
    lines,lengths = gather(h,m,[events(ids[i]) for i in idx])
    z = decide(h[:,-1],weight,head,kind[idx])
    z.masked_fill_(torch.arange(10,device=h.device)>=width[idx,None],-1e4)
    return lines,lengths,h[:,-1],z


@torch.no_grad()
def extract(lm,head,weight,ids,k,w):
    n,d = len(ids),weight.size(1)
    out = [torch.empty(shape,dtype=dtype,device='cuda') for shape,dtype in [
        ((n,7,d),weight.dtype),((n,),torch.long),((n,d),weight.dtype),((n,10),torch.float32)]]
    start = clock()
    for j,g in enumerate(chunks(ids,15000,48)):
        for dest,v in zip(out,capture(lm,head,weight,ids,k,w,g)):
            dest[g] = v
        if j%75==0:
            print('encode',j,clock()-start,flush=True)
    assert all(torch.isfinite(t).all() for t in out)
    return out


def train(data,y,gold,acts,target,seed,r):
    torch.manual_seed(seed)
    net = Tracker().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.00055)
    rng = np.random.default_rng(seed)
    n = len(gold)
    costs = []
    for epoch in range(6):
        for group in np.array_split(rng.permutation(n//2),64):
            idx = (group[:,None]*2+np.arange(2)).reshape(-1)
            replay = n+rng.choice(r,64,replace=False)
            loss = objective(net,[a[idx] for a in data],y[idx],gold[idx],acts[idx],
                             None if target is None else target[idx])
            prior = data[-1][replay]
            z = net(*[a[replay] for a in data])[0]
            preservation = F.kl_div(F.log_softmax(z/2,1),F.softmax(prior/2,1),reduction='batchmean')*4
            loss = loss+.75*preservation+.15*F.cross_entropy(z,y[replay])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            costs.append(float(loss.detach()))
    return net.eval(),costs


@torch.no_grad()
def benchmark(lm,head,weight,ids,k,w,net):
    samples = []
    for j in range(-4,40):
        i = (j%10)*100+(j*13)%100
        if j==0:
            torch.cuda.reset_peak_memory_stats()
        start = clock()
        inputs = capture(lm,head,weight,ids,k,w,[i])
        z = inputs[-1] if net is None else net(*inputs)[0]
        z.argmax(1).cpu()
        if j>=0:
            samples.append(1000*(clock()-start))
    return dict(samples=samples,ms=np.percentile(samples,[50,95]).tolist(),peak=torch.cuda.max_memory_allocated())


def run(key):
    from transformers import Qwen3_5ForConditionalGeneration
    read = lambda k:json.loads(Path(k+'.json').read_text())
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    audit = read('data')
    for name,digest in audit['hashes'].items():
        verify(Path(name),digest)
    verify(Path('prism.safetensors'),audit['prism'])
    parent = key+'.safetensors'
    verify(Path(parent),audit['parent'][parent])
    info = read('meta')
    n,r,c,t = info['splits']
    start_test = n+r+c
    assert len(info['labels'])==start_test
    y,k,w,gold,acts = [torch.tensor(info[name],device='cuda') for name in ('labels','types','widths','states','actions')]
    ids = [row.tolist() for row in np.split(np.fromfile('ids.bin',dtype='<i4'),np.cumsum(info['lengths'])[:-1])]
    spec = read('models')[key]
    start = clock()
    torch.backends.cuda.enable_cudnn_sdp(False)
    stats = dict(device=torch.cuda.get_device_name(),timing={},temps={},train_s={},costs={})
    Path(key).mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name:download(key,spec,name),spec['files']))
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(key,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    head = restore_parent(lm,load_file(parent))
    weight = lm.lm_head.weight[info['letters']]
    stats['frozen'] = sum(p.numel() for module in (lm,head) for p in module.parameters())
    begin = clock()
    data = extract(lm,head,weight,ids,k,w)
    stats.update(extract_s=clock()-begin,extract_peak=torch.cuda.max_memory_allocated())
    print(key,'encoded',stats['extract_s'],flush=True)
    target,stats['prism_teacher_accuracy'] = prism_targets(gold,acts)
    timing = lambda net:benchmark(lm,head,weight,ids[start_test:],k[start_test:],w[start_test:],net)
    stats['timing']['parent'] = timing(None)
    results,diagnostics = {},{}
    for seed in SEEDS:
        for mode in ('plain','prism'):
            arm = f'{mode}-{seed}'
            torch.cuda.reset_peak_memory_stats()
            begin = clock()
            net,costs = train(data,y,gold,acts,target if mode=='prism' else None,seed,r)
            stats['train_s'][arm] = clock()-begin
            stats['costs'][arm] = costs
            stats['trainable_'+mode] = sum(p.numel() for name,p in net.named_parameters()
                                           if mode=='prism' or not name.startswith('predict.'))
            stats['peak_'+arm] = torch.cuda.max_memory_allocated()
            print(key,arm,stats['train_s'][arm],np.mean(costs[-64:]),flush=True)
            if seed==17:
                stats['timing'][mode] = timing(net)
            save_file({name:p for name,p in net.state_dict().items() if not name.startswith('predict.')},
                      str(out/(key+'-'+arm+'.safetensors')))
            with torch.no_grad():
                logits,v,roles,_ = net(*[a[n+r:] for a in data])
                assert torch.isfinite(logits).all()
                diag = slice(c+2600,c+3320)
                diagnostics[arm] = dict(slots=v[diag].argmax(-1).tolist(),roles=roles[diag].argmax(-1).tolist())
                results[arm] = logits[c:].tolist()
                kinds = k[n+r:start_test]
                stats['temps'][arm] = [temperatures(logits[:c][kinds==typ],y[n+r:][kinds==typ]) for typ in range(3)]
    results['parent'] = data[-1][start_test:].tolist()
    stats['temps']['parent'] = read(key+'-parent')['temps']['twice']
    stats['total_s'] = clock()-start
    for name,value in [('training',stats),('predictions',results),('diagnostics',diagnostics)]:
        (out/(key+'-'+name+'.json')).write_text(json.dumps(value))


if __name__=='__main__':
    run(sys.argv[1])
