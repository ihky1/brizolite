"""Offline evaluation on groups of four. Jev only sees public raw prompts."""
from hashlib import sha256
import json
import numpy as np
from experiments.ray13_data import OUT,ROOT,TEST,prompts,LAST
from experiments.ray111_jev import payload
from experiments.ray11_analysis import calibration
from experiments.ray12_eval import read,stats
from experiments.ray124_data import trajectories
from experiments.ray124_eval import metric


def live():
    pairs = prompts()
    digest = sha256(json.dumps(pairs).encode()).hexdigest()
    if (ROOT/'jev.jsonl').exists():
        rows = sorted(map(json.loads,(ROOT/'jev.jsonl').read_text().splitlines()),key=lambda r:r['i'])
        for i,(r,p) in enumerate(zip(rows,pairs,strict=True)):
            assert i==r['i'] and r['request']==payload(*p)
        cache = dict(model=rows[0]['request']['model'],p=[r['p'] for r in rows],digest=digest,
                     tokens=sum(r['tokens'] for r in rows),network_ms=np.percentile([r['seconds']*1000 for r in rows],[50,95]).tolist())
        (OUT/'jev.json').write_text(json.dumps(cache,indent=2))
    cache = read(OUT/'jev.json')
    assert cache['digest']==digest and cache['model']=='jev-1.16.0'
    return np.array(cache['p'])


from experiments.ray127_eval import report,effect


def counter(p,y):
    p = p.reshape(-1,2,2)
    y = y.reshape(-1,2,2)
    correct = (p>.5)==y
    return dict(correct=int(correct.sum()),exact=int(correct.all((1,2)).sum()),
                fact_pairs=int(correct.all(1).sum()),criterion_pairs=int(correct.all(2).sum()),
                changed_fact=float(((p[:,0]>.5)!=(p[:,1]>.5)).mean()),
                changed_question=float(((p[:,:,0]>.5)!=(p[:,:,1]>.5)).mean()),
                by_type=correct.reshape(-1,2,2,2).mean((0,2,3)).tolist())


def decode():
    order = np.asarray(read(ROOT/'order.json'))
    assert np.array_equal(np.sort(order),np.arange(2080))
    return {k:np.asarray(p)[np.argsort(order)] for k,p in read(OUT/'predictions.json').items()}


def main():
    data = decode()
    data['jev'] = live()
    groups = read(ROOT/'local.json')
    y = np.array([v[2] for v in groups])
    prev = np.array([v[2] for v in read(LAST/'local.json')])
    original = np.array([y for rows in read(ROOT.parent/'ray125/local.json').values() for d,q,y in rows])
    assert len(set(prompts()))==800
    r,hits = {},{}
    for k,p in data.items():
        if k.endswith('_sign'):
            continue
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        z = p[:640].reshape(-1,4)
        hits[k] = (z>.5)==y[:160]
        a = report(z,y[:160])
        a['tasks'] = {t:report(v,g) for t,v,g in zip(TEST,np.split(z,4),np.split(y[:160],4))}
        a['counter'] = counter(p[640:800],y[160:])
        if k!='jev':
            a['prior'] = report(p[800:1440],prev)
            a['original'] = int(((p[1440:]>.5)==original).sum())
        if k+'_sign' in data:
            sign = data[k+'_sign'][:640].reshape(-1,4)>.5
            a['polarity'] = ((sign==np.array([0,0,1,1])).mean(0)).tolist()
        r[k] = a
        print(k,a['correct'],a['exact'],[v['correct'] for v in a['tasks'].values()],
              a['counter']['correct'],a['counter']['exact'],a.get('prior',{}).get('correct'),a.get('original'))
    for k,v in hits.items():
        r[k]['effects'] = {ref:dict(exact=effect(v.all(1),u.all(1)),accuracy=effect(v.mean(1),u.mean(1)))
                           for ref,u in hits.items() if ref!=k}
    (OUT/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
