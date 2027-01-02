"""Supervise legal actions and probability of reaching the right next state."""
from experiments.ray_v182 import (torch, np, Ground, Path, os, json, verify, load_file, run, gc, objective)
from experiments.ray_v183 import baseline


def transition_loss(outputs,choices):
    intent,_,role = outputs
    k,a,b,match = choices.unbind(-1)
    valid = k>=0
    active = valid.any(1)
    allowed = (k.unsqueeze(-1)==torch.arange(intent.size(1),device=k.device)).any(1)
    illegal = (intent.softmax(-1)*~allowed).sum(1)
    logits = intent.gather(1,k.clamp_min(0))+role[:,0].log_softmax(-1).gather(1,a.clamp_min(0))
    logits += (b>=0)*role[:,1].log_softmax(-1).gather(1,b.clamp_min(0))
    all_mass = logits.masked_fill(~valid,-1e5).logsumexp(1)
    good_mass = logits.masked_fill(match!=1,-1e5).logsumexp(1)
    return ((illegal+all_mass-good_mass)*active).sum()/active.sum().clamp_min(1)


def features(scores):
    def probs(x):
        z = np.exp(x-x.max(-1,keepdims=True))
        return z/z.sum(-1,keepdims=True)
    intent,tags,roles = map(probs,scores)
    return np.column_stack((np.ones(len(intent)),intent,intent.max(1),roles.max(2),
                            tags[:,:,1:].max(1),np.sort(roles,axis=-1)[:,:,-2]))


def quality(scores,y,a,b):
    intent,_,roles = scores
    return ((intent.argmax(1)==y)&((a<0)|(roles[:,0].argmax(1)==a))&
            ((b<0)|(roles[:,1].argmax(1)==b))).astype(float)


def fit(small,expert,y,a,b):
    x = features(small)
    advantage = quality(expert,y,a,b)-quality(small,y,a,b)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@advantage)


def train(feat,valid,rows,seed,config):
    key,out = config
    torch.manual_seed(seed)
    net = Ground(feat.size(2))
    file = f'{key}-{seed}.safetensors'
    path = Path('prior')/file
    verify(path,json.loads(Path('prior.json').read_text())[file])
    net.load_state_dict(load_file(str(path)))
    net.to(feat.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.00035)
    costs = []
    x,y,t,p,q = zip(*rows)
    transitions = json.loads(Path('transitions.json').read_text())
    width = max(map(len,transitions))
    tensors = [torch.tensor(z,device=feat.device) for z in (x,y,[v+[-100]*(32-len(v)) for v in t],
        list(zip(p,q)),[v+[[-1]*4]*(width-len(v)) for v in transitions])]
    for _ in range(4):
        losses = []
        for batch in torch.randperm(len(rows),device=feat.device).split(256):
            ids,op,tags,ptr,candidates = [v[batch] for v in tensors]
            outputs = net(feat[ids],valid[ids])
            loss = objective(outputs,op,tags,ptr)+.5*transition_loss(outputs,candidates)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        costs.append(float(np.mean(losses)))
    net.eval()
    with torch.no_grad():
        idx,y,a,b = np.array(json.loads(Path('calibration.json').read_text())).T
        chunks = [net(feat[i],valid[i]) for i in np.array_split(idx,12)]
        scores = [torch.cat(z).cpu().numpy() for z in zip(*chunks)]
        if key=='ettin':
            np.savez(f'cal-{seed}.npz',*scores)
        else:
            with np.load(f'cal-{seed}.npz') as raw:
                small = [raw[k] for k in raw.files]
            weights = fit(small,scores,y,a,b)
            (out/f'route-{key}-{seed}.json').write_text(json.dumps(weights.tolist(),allow_nan=False))
    return net,costs


if __name__=='__main__':
    out = Path(os.environ['NOVA_OUTPUT'])
    out.mkdir(parents=True,exist_ok=True)
    read = lambda k:json.loads(Path(k+'.json').read_text())
    audit = read('data')
    for f,digest in audit['hashes'].items():
        verify(Path(f),digest)
    torch.backends.cuda.enable_cudnn_sdp(False)
    for key in ('ettin','base','know'):
        run(key,out,read,audit,(key,out),baseline,trainer=train)
        gc.collect()
        torch.cuda.empty_cache()
