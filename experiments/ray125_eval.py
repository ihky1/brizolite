"""Score public tasks, stored sessions, retention and action discrimination."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray125_data import ROOT, OUT, TASKS, prompts
from experiments.ray124_data import trajectories
from experiments.ray124_eval import metric
from experiments.ray111_jev import payload
from experiments.ray12_eval import sigmoid,read,stats
from experiments.ray11_analysis import calibration


def live():
    digest = sha256(json.dumps(prompts()).encode()).hexdigest()
    if (ROOT/'jev.jsonl').exists():
        rows = sorted(map(json.loads,(ROOT/'jev.jsonl').read_text().splitlines()),key=lambda x:x['i'])
        assert len(rows)==640
        for i,(r,p) in enumerate(zip(rows,prompts(),strict=True)):
            assert i==r['i'] and r['request']==payload(*p)
        cache = dict(digest=digest,model=rows[0]['request']['model'],tokens=sum(r['tokens'] for r in rows),
                     p=[r['p'] for r in rows],network_ms=np.percentile([r['seconds']*1000 for r in rows],[50,95]).tolist())
        (OUT/'jev.json').write_text(json.dumps(cache))
    cache = read(OUT/'jev.json')
    assert cache['digest']==digest and cache['model']=='jev-1.16.0'
    return dict(zip(TASKS,np.split(np.array(cache['p']),4)))


def panel(probs,rows):
    hits = {}
    report = {}
    for task in TASKS:
        y = np.array([v for d,q,v in rows[task]])
        p = np.asarray(probs[task])
        assert p.shape==y.shape==(160,) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        hits[task] = ((p>.5)==y).astype(float)
        report[task] = calibration(p,y)
        if task in ('bank','science'):
            assert np.array_equal(y,np.tile([1,0],80))
            a,b = p.reshape(-1,2).T
            report[task].update(rank=float(np.mean((a>b)+.5*(a==b))),ties=int((a==b).sum()),
                                both=int(hits[task].reshape(-1,2).all(1).sum()))
            hits[task] = hits[task].reshape(-1,2).mean(1)
    report['macro'] = float(np.mean([x.mean() for x in hits.values()]))
    return report,hits


def paired(a,b):
    rng = np.random.default_rng(125)
    diff = [a[t]-b[t] for t in TASKS]
    boot = np.mean([rng.choice(x,(5000,len(x))).mean(1) for x in diff],0)
    return dict(delta=float(np.mean([x.mean() for x in diff])),ci=np.percentile(boot,[2.5,97.5]).tolist())


def sessions():
    from experiments.ray125_memory import World,SlotWriter
    from safetensors.torch import load_file
    import re
    writer = SlotWriter()
    writer.load_state_dict(load_file(OUT/'writer.safetensors'))
    match = []
    for resolved,raw,_,_ in trajectories(True):
        d = resolved[0][0]
        inventory = re.findall(r'([a-zA-Z]+): (present|absent)\.',d)
        assert len(inventory)==4
        world = World(writer,[n for n,_ in inventory],[v=='present' for _,v in inventory])
        prefix = d.split(inventory[0][0]+': ')[0]
        group = []
        for (history,_),(expected,_) in zip(raw,resolved[1:]):
            command = history[:-1].split('. ')[-1].split('Updates in order: ')[-1]
            current = world.apply(command)
            text = prefix+' '.join(f'{name}: '+('present.' if v else 'absent.') for name,v in current.items())
            group.append(text==expected)
        match.append(group)
    return np.array(match)


def main():
    rows = read(ROOT/'local.json')
    meta = read(OUT/'data.json')
    for task in TASKS:
        assert sha256(json.dumps([(d,q) for d,q,y in rows[task]]).encode()).hexdigest()==meta[task]['digest']
    parent = read(OUT/'parent.json')
    mem = read(OUT/'memory.json')
    out,hits = {},{}
    for k,p in [('jev',live()),('parent',parent),('specialist',read(OUT/'specialist.json'))]:
        probs = p if k=='jev' else {t:sigmoid(np.array(p[t])) for t in TASKS}
        out[k],hits[k] = panel(probs,rows)
        print(k,[round(out[k][t]['accuracy']*160) for t in TASKS],out[k]['macro'])
    out['effects'] = {k:paired(hits['specialist'],hits[k]) for k in ('parent','jev')}
    out['retention'] = {}
    for k in ('transfer','fresh'):
        a,b = [np.array(x[k]) for x in (parent,mem)]
        out['retention'][k] = dict(same=int(((a>0)==(b>0)).sum()),accuracy=stats(sigmoid(b))['accuracy'])
    groups = list(trajectories(True))
    gold = np.array([y[1:] for _,_,_,y in groups])
    actions = np.array([a for _,_,a,_ in groups])
    state = sessions()
    z = np.array(parent['probe']).reshape(-1,11)
    out['memory'] = dict(exact=int(state.sum()),complete=int(state.all(1).sum()),
                         raw=metric(sigmoid(z[:,6:]),gold))
    if state.all():
        out['memory']['persisted'] = metric(sigmoid(z[:,1:6]),gold)
    for k in ('before','after'):
        out[k] = dict(binding=float((np.array(mem[k+'_slot']).reshape(-1,5)==actions).mean()),
                      forecasts=[metric(sigmoid(np.array(mem[k+str(i)])),gold) for i in range(4)])
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
