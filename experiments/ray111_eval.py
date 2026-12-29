"""Numerical report only. No live API calls or generated UI."""
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import torch
from experiments.ray_v111 import ARMS,ROOT,restore,batch,load_head,score
from experiments.ray11_holdout import held
from experiments.ray11_analysis import calibration,effect
from experiments.ray111_jev import payload
from experiments.ray10_eval import DATA,validation,compare
from experiments.ray_v11 import ROOT as PARENT


def write(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2))


def stats(p):
    p = np.asarray(p)
    assert p.shape==(640,) and np.isfinite(p).all()
    y = np.tile([1,0,0,1],160)
    ok = ((p>.5)==y).reshape(-1,2,2)
    per = ok.all((1,2)).reshape(8,20).mean(1)
    z = (p>.5).reshape(-1,2,2)
    return dict(**calibration(p,y),complete=effect(per),by_template=per.tolist(),
                fact_pairs=int(ok.all(1).sum()),opposite_pairs=int(ok.all(2).sum()),
                changed_fact=float((z[:,0]!=z[:,1]).mean()),changed_q=float((z[:,:,0]!=z[:,:,1]).mean()),
                scores=p.tolist())


def jev(test):
    rows = list(map(json.loads,Path('runs/ray111/jev.jsonl').read_text().splitlines()))
    assert [r['i'] for r in rows]==list(range(640))
    assert all(r['request']==payload(*pair) for r,pair in zip(rows,test,strict=True))
    return dict(**stats([r['p'] for r in rows]),model='jev-1.16.0',tokens=sum(r['tokens'] for r in rows),
                network_ms=np.percentile([1000*r['seconds'] for r in rows],[50,95]).tolist())


@torch.inference_mode()
def multiple(net,heads,pairs):
    z = {k:[] for k in ['direct',*heads]}
    for i in range(0,len(pairs),64):
        f = batch(net,pairs[i:i+64])
        z['direct'].extend(f[1].flatten().tolist())
        for key,h in heads.items():
            z[key].extend(h(*f).tolist())
    return {k:np.array(v) for k,v in z.items()}


def transfer(net,heads):
    test = [p for _,g in held() for p in g]
    old = json.loads((PARENT/'holdout.json').read_text())
    assert old['sha256']==sha256(json.dumps(test).encode()).hexdigest()
    result = {'jev':jev(test),'core11_refined':stats(old['arms']['full']['probabilities'])}
    for k,z in multiple(net,heads,test).items():
        result[k] = stats(torch.tensor(z).sigmoid().numpy())
    np.testing.assert_allclose(result['direct']['scores'],old['arms']['full-0']['probabilities'],atol=2e-5)
    for k,d in result.items():
        d['vs_direct'] = effect(np.array(d['by_template'])-result['direct']['by_template'])
        d['vs_complete'] = effect(np.array(d['by_template'])-result['complete']['by_template'])
        print(k,d['accuracy'],d['complete']['delta'],d['fact_pairs'],d['opposite_pairs'],flush=True)
    write('transfer.json',result)


def panels(net,heads):
    old = json.loads((PARENT/'full-direct.json').read_text())
    rte,rhash = validation('RTE')
    copa,chash = validation('COPA')
    raw = (DATA/'boolq.jsonl').read_bytes()
    assert [rhash,chash,sha256(raw).hexdigest()]==[old['hashes'][k] for k in ('rte','copa','boolq.jsonl')]
    rows = list(map(json.loads,raw.splitlines()))
    r = multiple(net,heads,[(v['premise'],'Does the text imply this? '+v['hypothesis']) for v in rte])
    c = multiple(net,heads,[(v['premise'],v['question']+': '+v[k]) for v in copa for k in ('choice1','choice2')])
    b = multiple(net,heads,[(v['passage'],v['question']+'?') for v in rows])
    out = {}
    for key in r:
        y = np.array([bool(v['label']) for v in rows])
        hits = dict(old['hits'])
        hits['rte'] = ((r[key]>=0)==[v['label']=='entailment' for v in rte]).tolist()
        hits['copa'] = (c[key].reshape(-1,2).argmax(1)==[v['label'] for v in copa]).tolist()
        hits['boolq'] = ((b[key]>=0)==y).tolist()
        if key=='direct':
            assert hits==old['hits']
        scores = {k:float(np.mean(v)) for k,v in hits.items()}
        d = dict(hits=hits,scores=scores,macro=float(np.mean(list(scores.values()))),
                 brier=float(((1/(1+np.exp(-b[key]))-y)**2).mean()))
        d['effects'] = compare(old,d)
        if key=='complete':
            write('complete.json',d)
        del d['hits']
        out[key] = d
        print(key,d['macro'],flush=True)
    write('panels.json',out)


@torch.inference_mode()
def latency(net,head):
    torch.set_num_threads(1)
    pairs = [(r['premise'],r['hypothesis']) for r in validation('RTE')[0][:276]]
    out = {}
    for size in (1,8):
        elapsed = dict(direct=[],complete=[])
        for i in range(0,272 if size==8 else 276,size):
            for name in (['direct','complete'] if (i//size)%2 else ['complete','direct']):
                start = perf_counter()
                if name=='direct':
                    net.score(pairs[i:i+size])
                else:
                    score(net,head,pairs[i:i+size])
                elapsed[name].append((perf_counter()-start)*1000)
        out[size] = {k:np.percentile(v[2 if size==8 else 20:],[50,95]).tolist() for k,v in elapsed.items()}
    write('latency.json',out)


if __name__=='__main__':
    torch.set_num_threads(4)
    net = restore('full')
    net.depth = 0
    heads = {k:load_head(k) for k in ARMS}
    transfer(net,heads)
    panels(net,heads)
    latency(net,heads['complete'])
