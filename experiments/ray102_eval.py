"""Private, read-only reuse of the archived panel. No calibration on it."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
import torch
from experiments.ray101_eval import PRIVATE,band,metrics
from experiments.ray101_baseline import ROOT,read
from experiments.ray_v102 import Decision,ARMS,CKPT,JUDGE,FITS
from experiments.ray_v101 import Judgment


def delta(rows,k,base):
    groups = {}
    for r in rows:
        groups.setdefault(r['id'],[]).append(int(band(r[k])==band(r['jev']))-int(band(r[base])==band(r['jev'])))
    idx = np.random.default_rng(102).integers(len(groups),size=(5000,len(groups)))
    counts = np.array([len(v) for v in groups.values()])
    diff = np.array([sum(v) for v in groups.values()])
    return dict(delta=float(diff.sum()/len(rows)),ci=np.percentile(diff[idx].sum(1)/counts[idx].sum(1),[2.5,97.5]).tolist())


def summary(rows,key):
    view = [dict(r,core101=r[key],fits101=r.get('fit_'+key),
                 bars={name:[*vals[:2],vals[3+ARMS.index(key)]] for name,vals in r.get('bars',{}).items()}) for r in rows]
    return metrics(view,'core101')


def run():
    sys.path.insert(0,str(ROOT))
    import probe
    rows = json.loads((PRIVATE/'core101.json').read_text())
    hashes = set(json.loads((CKPT/'question-hashes.json').read_text()))
    assert len(rows)==158
    for r,(source,_) in zip(rows,read(probe),strict=True):
        assert all(r[k]==v for k,v in source.items())
        assert sha256(r['q'].strip().casefold().encode()).hexdigest() not in hashes
    ctx = [r for r in rows if r['set']=='context']
    result = {k:metrics(rows,k) for k in ('ray','core101','jev')}
    result.update(ms={},n=len(rows),scenarios=len({r['id'] for r in rows}))
    for key in (*ARMS,'core101'):
        torch.set_num_threads(4)
        net = Judgment().load() if key=='core101' else Decision(key).load()
        if key in ARMS:
            probs = net.distribution([(JUDGE,r['q'],r['d']) for r in rows])
            for r,p in zip(rows,probs.tolist(),strict=True):
                r[key] = p[0]+.5*(p[2]+p[3])
                r['dist_'+key] = p
            for r,v in zip(ctx,net.rate([(FITS,r['q'],r['d']) for r in ctx]),strict=True):
                r['fit_'+key] = v
            bars = [(r,r['kind']+'_'+n,c) for r in ctx for n,c in probe.TOPICS[r['kind']]]
            for (r,k,_),v in zip(bars,net.rate([(c,r['q'],r['d']) for r,k,c in bars]),strict=True):
                r['bars'][k].append(v)
            result[key] = summary(rows,key)
            result[key]['vs101'] = delta(rows,key,'core101')
            print(key,result[key]['agree'],flush=True)
        torch.set_num_threads(1)
        times = []
        for r in rows[:10]+rows:
            start = perf_counter()
            net.judge(r['q'],r['d'])
            times.append((perf_counter()-start)*1000)
        result['ms'][key] = np.percentile(times[10:],[50,95]).tolist()
        del net
    result['e5_minus_dual'] = delta(rows,'e5','dual')
    (PRIVATE/'core102.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    (CKPT/'yesman.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
