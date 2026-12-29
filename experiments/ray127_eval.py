"""Offline evaluation on groups of four. Jev only sees public raw prompts."""
from hashlib import sha256
import json
import numpy as np
from experiments.ray127_data import OUT,ROOT,TEST,prompts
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


def report(p,y):
    p = p.reshape(-1,4)
    assert p.shape==y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    z = p>.5
    ok = z==y
    return dict(**calibration(p.flatten(),y.flatten()),correct=int(ok.sum()),exact=int(ok.all(1).sum()),
                by_position=ok.mean(0).tolist(),pairs=int(ok.reshape(-1,2).all(1).sum()),
                agree=float((z[:,::2]==z[:,1::2]).mean()),flip=float((z[:,:2]!=z[:,2:]).mean()),
                stable_correct=int((ok[:,:2]&ok[:,2:]).sum()))


def effect(a,b):
    rng = np.random.default_rng(127)
    d = (a.astype(float)-b).reshape(4,40)
    boot = np.mean([rng.choice(v,(5000,40)).mean(1) for v in d],axis=0)
    return dict(delta=float(d.mean()),ci=np.percentile(boot,[2.5,97.5]).tolist())


def decode():
    order = np.asarray(read(ROOT/'order.json'))
    assert np.array_equal(np.sort(order),np.arange(3840))
    return {k:np.asarray(p)[np.argsort(order)] for k,p in read(OUT/'predictions.json').items()}


def main():
    data = decode()
    novelty = data.pop('unknown')[:640]
    a,b = novelty[:320],novelty[320:]
    detection = dict(auroc=float(((b[:,None]>a)+.5*(b[:,None]==a)).mean()),
                     false_positive=float((a>.5).mean()),recall=float((b>.5).mean()))
    data['jev'] = live()
    groups = read(ROOT/'local.json')
    y = np.array([v[2] for v in groups])
    assert len(set(prompts()))==640 and [t for t,g,v in groups]==[t for t in TEST for _ in range(40)]
    gold = np.array([v[3][1:] for v in trajectories(True)])
    key = np.array(read(ROOT.parent/'ray126/order.json')['keep'])
    r,correct = {},{}
    for name,p in data.items():
        fresh = p[:640].reshape(-1,4)
        correct[name] = (fresh>.5)==y
        result = report(fresh,y)
        result['tasks'] = {t:report(x,w) for t,x,w in zip(TEST,np.split(fresh,4),np.split(y,4))}
        if name!='jev':
            prev = read(ROOT.parent/'ray125/local.json')
            labels = np.array([v for rows in prev.values() for _,_,v in rows])
            result['previous'] = int(((p[640:1280]>.5)==labels).sum())
            result['reworded'] = int(((p[1280:1920][key]>.5)==labels[key]).sum())
            result['inventory'] = metric(p[1920:2560],gold)
            for k,start in [('transfer',2560),('fresh122',3200)]:
                result[k] = stats(p[start:start+640])
                result[k].pop('scores')
        r[name] = result
        print(name,result['correct'],result['exact'],[x['correct'] for x in result['tasks'].values()],
              result.get('previous'),result.get('reworded'))
    for name,hit in correct.items():
        r[name]['effects'] = {k:dict(exact=effect(hit.all(1),v.all(1)),accuracy=effect(hit.mean(1),v.mean(1)))
                              for k,v in correct.items() if k!=name}
    r['detection'] = detection
    (OUT/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
