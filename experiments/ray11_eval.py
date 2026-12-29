"""Evaluation-only. Measure direct and iterative readouts on identical features."""
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from experiments.ray_v104 import model, ROOT as PREV
from experiments.ray_v11 import restore, ROOT
from experiments.ray11_holdout import held
from experiments.ray10_eval import tasks,compare,panels,PRIMARY,evaluate_panel,validation
from experiments.ray103_eval import stats,cases,JUDGE
from experiments.ray103_report import build


def write(name,data):
    (ROOT/name).write_text(json.dumps(data,indent=2))


def metric(z):
    z = z.reshape(-1,2,2)
    ok = (z>0)==np.eye(2,dtype=bool)
    by = ok.all((1,2)).reshape(8,20).mean(1)
    ci = np.random.default_rng(11).choice(by,(5000,len(by))).mean(1)
    names = list(dict(held()))
    return dict(accuracy=float(ok.mean()),opposites=float(ok.all(2).mean()),
                facts=float(ok.all(1).mean()),complete=float(by.mean()),
                by_template=dict(zip(names,by.tolist())),ci=np.percentile(ci,[2.5,97.5]).tolist())


@torch.inference_mode()
def diagnostics():
    rows = list(cases())
    scores = json.loads((PREV/'jev.json').read_text())
    out = {k:scores[k] for k in ('jev-1.14.0','jev-1.16.0','control')}
    test = [p for _,group in held() for p in group]
    report = dict(sha256=sha256(json.dumps(test).encode()).hexdigest(),n=len(test),arms={})
    pairs = test+[(r['context'],r['question']) for r in rows]
    for arm in ('control','partial','full'):
        net = model('control') if arm=='control' else restore(arm)
        if arm=='control':
            logits = [np.array(net.score(pairs))]
        else:
            logits = torch.cat([torch.stack(net.logits(net.inputs(pairs[i:i+64])))
                                for i in range(0,len(pairs),64)],1).numpy()
        for depth,z in enumerate(logits):
            key = arm if arm=='control' or depth==3 else f'{arm}-{depth}'
            v = report['arms'][key] = metric(z[:len(test)])
            v["probabilities"] = torch.tensor(z[:len(test)]).sigmoid().tolist()
            p = torch.tensor(z[len(test):]).sigmoid().numpy()
            if key=='control':
                np.testing.assert_allclose(p,out[key]['scores'],atol=1e-4)
            else:
                out[key] = stats(p,rows)
            print(key,v['complete'],v['accuracy'],out[key]['paired'],flush=True)
    write('holdout.json',report)
    write('jev.json',out)
    build(ROOT,Path('runs/ray11'),{'full':'Core-11 Full','partial':'Core-11 Partial',
          'control':'Core-10.4','jev-1.14.0':'Jev 1.14','jev-1.16.0':'Jev 1.16'},'full','11')


@torch.inference_mode()
def evaluate(arm):
    net = restore(arm)
    torch.set_num_threads(4)
    # Record both readouts in one encoder pass. Reuse identical pools.
    direct = {}
    original = net.score

    def paired_score(pairs,task='binary'):
        key = (task,sha256(json.dumps(pairs).encode()).hexdigest())
        if net.depth==0:
            return direct[key]
        if task!='binary':
            direct[key] = original(pairs,task)
            return direct[key]
        z = torch.cat([torch.stack(net.logits(net.inputs(pairs[i:i+64])))
                       for i in range(0,len(pairs),64)],1)
        direct[key] = z[0].tolist()
        return z[-1].tolist()

    net.score = paired_score
    hits,r = tasks(net)
    net.depth = 0
    base,plain = tasks(net)
    del net.score
    net.depth = 3
    assert plain['hashes']==r['hashes']
    plain['hits'] = {k:v.tolist() for k,v in base.items()}
    plain['scores'] = {k:float(v.mean()) for k,v in base.items()}
    plain['macro'] = float(np.mean(list(plain['scores'].values())))
    write(arm+'-direct.json',plain)
    r['hits'] = {k:v.tolist() for k,v in hits.items()}
    r['scores'] = {k:float(v.mean()) for k,v in hits.items()}
    r['macro'] = float(np.mean(list(r['scores'].values())))
    sets,_ = panels()
    scores = [evaluate_panel(net,sets[k]) for k in PRIMARY]
    r['rules'] = {k:float(np.mean([s[k] for s in scores])) for k in ('paired','exact','brier')}
    parent = json.loads((PREV/'control.json').read_text())
    assert r['hashes']==parent['hashes']
    r['effects'] = compare(parent,r)
    r['refinement'] = compare(plain,r)
    write(arm+'.json',r)
    print(arm,r['scores'],r['effects']['macro'],flush=True)
    private = Path('runs/yesman/core102.json')
    if private.exists():
        from experiments.ray101_eval import band
        rows = json.loads(private.read_text())
        p = net.judgment.rate([(JUDGE,row['q'],row['d']) for row in rows])
        r['agreement'] = sum(int(band(v)==band(row['jev'])) for v,row in zip(p,rows,strict=True))
    torch.set_num_threads(1)
    r['ms'] = {}
    for key,m in [('parent',model('control')),('recursive',net),('direct',net)]:
        if key=='direct':
            m.depth = 0
        elapsed = []
        for v in validation('RTE')[0][:276]:
            t = perf_counter()
            m.score([(v['premise'],v['hypothesis'])])
            elapsed.append((perf_counter()-t)*1000)
        r['ms'][key] = np.percentile(elapsed[20:],[50,95]).tolist()
    write(arm+'.json',r)
    return r


if __name__=='__main__':
    torch.set_num_threads(4)
    diagnostics()
    full = evaluate('full')
    partial = evaluate('partial')
    write('effects.json',compare(partial,full))
