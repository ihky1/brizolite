"""One E5, matched simulator and JEPA continuations."""
from experiments.ray_v103 import (Unified, Dynamics, transitions, schedule, evaluate,
    torch, F, np, Path, json, save_file, load_file, perf_counter, sha256)
from experiments.prism07_data import step
from random import Random

OUT = Path('runs/ray104-model')
ROOT = Path('checkpoints/ray-v10.4')
PRISM = Path('checkpoints/prism-v0.11')
# A pair differs in one fact. Translations preserve the decision.
FRAMES = [
    ('Score: {}. Minimum: {}.|Does the player qualify?',
     'Результат: {}. Мінімум: {}.|Гравець проходить?',
     'Puntos: {}. Mínimo: {}.|¿Se clasifica?',
     'Score : {}. Minimum : {}.|Le joueur est-il qualifié ?'),
    ('{} kg of cargo. Limit {} kg.|Is the load too heavy?',
     '{} кг вантажу. Ліміт {} кг.|Вантаж надто важкий?',
     '{} kg de carga. Límite {} kg.|¿Pesa demasiado?',
     '{} kg de fret. Limite de {} kg.|Est-ce trop lourd ?'),
    ('I saved €{}. The ticket costs €{}.|Can I afford it?',
     'Я маю {} євро. Квиток коштує {} євро.|Мені вистачить грошей?',
     'Tengo {} euros. El billete cuesta {} euros.|¿Puedo pagarlo?',
     'J’ai {} euros. Le billet coûte {} euros.|Puis-je le payer ?'),
    ('My queue number is {}. They are serving {}.|Am I still waiting?',
     'Мій номер {}. Зараз обслуговують {}.|Я ще в черзі?',
     'Mi turno es {}. Atienden al {}.|¿Sigo esperando?',
     'Mon numéro est {}. On sert le {}.|Dois-je encore attendre ?')]
FLAGS = [
    (('active','inactive'),('активна','неактивна'),('activa','inactiva'),('active','inactive')),
    (('valid','expired'),('дійсна','прострочена'),('válida','caducada'),('valide','expirée'))]
CARD = ('Card {} is {}.|Can I use card {}?', 'Картка {} {}.|Можна використати картку {}?',
        'Tarjeta {} {}.|¿Puedo usar la tarjeta {}?', 'Carte {} {}.|Puis-je utiliser la carte {} ?')


def groups(n):
    rng = Random(104)
    for _ in range(n):
        low,mid,high = sorted(rng.sample(range(1,100),3))
        if rng.random()<.65:
            frame = rng.choice(FRAMES)
            yield [tuple(t.format(x,mid).split('|')) for t in frame for x in (high,low)]
        else:
            flag = rng.choice(FLAGS)
            yield [tuple(t.format(mid,v,mid).split('|')) for t,vs in zip(CARD,flag) for v in vs]


def contrast(logits):
    z = logits.float().view(-1,4,2)
    return (F.softplus(-z[:,:,0])+F.softplus(z[:,:,1])+
            F.softplus(1-z[:,:,0]+z[:,:,1])).mean() + .2*z.sigmoid().var(1).mean()


def tune(net):
    rows = list(transitions(32768))
    docs,qs,s,a = zip(*rows)
    x = net.inputs(list(zip(docs,qs)))
    gold = torch.tensor([step(v,u) for v,u in zip(s,a)],device='cuda')
    states = torch.tensor(s,device='cuda')
    acts = torch.tensor(a,device='cuda')[:,None]
    w = load_file('checkpoints/prism-v0.7/jepa.safetensors')
    m = Dynamics('jepa',w['bank'])
    m.load_state_dict(w)
    m.cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=3e-5)
    info = dict(parameters=sum(p.numel() for p in m.parameters()),steps=128)
    start = perf_counter()
    for i,idx in enumerate(torch.randperm(len(x),device='cuda').split(256)):
        z = m(states[idx],acts[idx])[0][:,0]
        loss = (1-F.cosine_similarity(z,m.bank[gold[idx]],dim=-1)).mean()
        loss += F.cross_entropy((10*z@m.bank.T).flatten(0,1),gold[idx].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    info.update(seconds=perf_counter()-start,loss=loss.item())
    save_file(m.state_dict(),OUT/'jepa.safetensors')
    with torch.no_grad():
        target = torch.cat([m(states[b],acts[b])[0][:,0] for b in torch.arange(len(x)).split(512)])
    return x,gold,target,m.bank,info


def model(arm):
    net = Unified().load()
    net.judgment.multi.encoder.layer[-2:].requires_grad_(True)
    w = load_file(ROOT/f'{arm}.safetensors')
    assert set(w)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(w,strict=False)
    return net.eval()


def main():
    OUT.mkdir(parents=True)
    torch.set_num_threads(5)
    net = Unified('e5').load().cuda()
    px,gold,target,bank,info = tune(net)
    pairs = [p for group in groups(4096) for p in group]
    cx = net.inputs(pairs)
    manifest = json.loads(Path('manifest.json').read_text())
    blob = Path('examples.bin').read_bytes()
    assert sha256(blob).hexdigest()==manifest['sha256']
    data = np.frombuffer(blob,'<i4').reshape(-1,130)
    x = torch.tensor(data[:,:128],device='cuda')
    y = torch.tensor(data[:,-1],dtype=torch.float32,device='cuda')
    rows = json.loads(Path('rows.json').read_text())
    rules = net.tok([q for q,p in rows],padding=True,return_tensors='pt').input_ids.cuda()
    labels = torch.tensor([p for q,p in rows],device='cuda')
    bits = torch.tensor([[float(evaluate(p)>>i&1) for i in range(4)] for _,p in rows],device='cuda')
    order = schedule(manifest['slices'],np.random.default_rng(17))[:1600]
    manifest.update(dynamics=info,contrast_sha256=sha256(json.dumps(pairs).encode()).hexdigest())
    for arm in ('control','prism'):
        net = Unified('e5').load().cuda().train()
        net.judgment.eval()
        heads = [p for p in net.parameters() if p.requires_grad]
        layers = net.judgment.multi.encoder.layer[-2:].requires_grad_(True)
        params = {k:p for k,p in net.named_parameters() if p.requires_grad}
        opt = torch.optim.AdamW([dict(params=heads),dict(params=layers.parameters())],fused=True)
        torch.manual_seed(17)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i,(g,idx) in enumerate(order):
            rate = min(1,(i+1)/100)*(1-.9*i/len(order))
            for group,lr in zip(opt.param_groups,(.00018,.000008)):
                group['lr'] = lr*rate
            opt.zero_grad(set_to_none=True)
            ids = torch.as_tensor(idx,device='cuda')
            ci = (torch.randint(4096,(8,1),device='cuda')*8+torch.arange(8,device='cuda')).flatten()
            pi = torch.randint(len(px),(64,),device='cuda')
            ri = torch.randint(len(rows),(80,),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                task = {1:'binary',4:'ranking',8:'action'}[g]
                logits = net.tasks[task](net.embed(x[ids])).flatten().float()
                loss = F.binary_cross_entropy_with_logits(logits,y[ids])
                if g>1:
                    loss += F.cross_entropy(logits.reshape(-1,g),y[ids].reshape(-1,g).argmax(1))
                loss += .35*contrast(net.tasks.binary(net.embed(cx[ci])))
                s,b = net(rules[ri])
                loss += F.cross_entropy(s.float().flatten(0,1),labels[ri].flatten())
                loss += .5*F.binary_cross_entropy_with_logits(b.float(),bits[ri])
                z = net.state(net.embed(px[pi])).view(-1,4,256).float()
                loss += .5*F.cross_entropy((10*z@bank.T).float().flatten(0,1),gold[pi].flatten())
                if arm=='prism':
                    loss += .5*(1-F.cosine_similarity(z,target[pi],dim=-1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
            if i%400==0:
                print(arm,i,loss.item(),perf_counter()-start,flush=True)
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        manifest[arm] = dict(seconds=perf_counter()-start,steps=len(order),device=torch.cuda.get_device_name(),
            total=sum(p.numel() for p in net.parameters()),trainable=sum(p.numel() for p in params.values()),
            peak=torch.cuda.max_memory_allocated())
        save_file({k:p.detach() for k,p in params.items()},OUT/f'{arm}.safetensors')
    (OUT/'training.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
