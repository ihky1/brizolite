"""Matched evaluation with no API calls."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from experiments.ray97_prism import scenes,worlds,rank_bits,planning,score,new_rules,evaluate
from experiments.ray10_eval import tasks,compare,panels,PRIMARY,evaluate_panel,validation,step
from experiments.ray_v103 import Unified,CKPT,alignment,transitions
from experiments.ray_v104 import ROOT,PRISM,model
from experiments.ray103_eval import stats,cases,JUDGE


@torch.inference_mode()
def plans(core):
    torch.set_num_threads(3)
    report,outputs = worlds(jepa_path=PRISM/"jepa.safetensors")
    rows = list(scenes())
    starts = np.array([s for _,s,*_ in rows])
    truth = np.array([r[-1] for r in rows])

    bank = load_file('checkpoints/prism-v0.7/jepa.safetensors')['bank']
    states = []
    current = starts
    for i in range(2):
        docs = [' '.join(f'{name}={v}' for name,v in zip(row[0],s)) for row,s in zip(rows,current)]
        x = core.inputs(list(zip(docs,[r[3][i] for r in rows])))
        z = torch.cat([core.state(core.embed(b)).view(-1,4,256) for b in x.split(64)])
        current = (z@bank.T).argmax(-1).numpy()
        states.append(current)
    report['aligned'] = score(np.stack(states,1),truth,starts,np.ones((len(rows),2),bool))
    outputs['aligned'] = rank_bits(current).reshape(-1,3,4)
    gold = [evaluate(p) for q,p in new_rules()]
    correct = (outputs['oracle'][:,None,:,:]&np.array(gold)[None,:,None,None])!=0
    valid = correct.sum(2)==1
    target = correct.argmax(2)
    report['decisions'] = int(valid.sum())
    rules = [m for m,_ in core.infer([q for q,p in new_rules()])]
    report['selection'] = {'ray': {k:float(planning(v,rules,valid,target).sum()/valid.sum())
                                   for k,v in outputs.items()}}
    return report


@torch.inference_mode()
def run(net):
    torch.set_num_threads(4)

    hits,r = tasks(net)
    r['hits'] = {k:v.tolist() for k,v in hits.items()}
    r['scores'] = {k:float(v.mean()) for k,v in hits.items()}
    r['macro'] = float(np.mean(list(r['scores'].values())))
    sets,_ = panels()
    scores = [evaluate_panel(net,sets[k]) for k in PRIMARY]
    r['rules'] = {k:float(np.mean([s[k] for s in scores])) for k in ('paired','exact','brier')}
    x,target,bank = alignment(net,1024,True)
    z = torch.cat([net.state(net.embed(b)).view(-1,4,256) for b in x.split(64)])
    rows = list(transitions(len(x),True))
    gold = torch.tensor([step(s,a) for _,_,s,a in rows])
    changed = (gold!=torch.tensor([s for _,_,s,a in rows])).any(1)
    ok = ((z@bank.T).argmax(-1)==gold).all(1)
    r['prism'] = dict(n=len(x),cosine=F.cosine_similarity(z,target,dim=-1).mean().item(),
                      exact=ok.float().mean().item(),changed_n=int(changed.sum()),
                      changed=ok[changed].float().mean().item(),copy=(~changed).float().mean().item(),
                      gold_action=float(((target@bank.T).argmax(-1)==gold).all(1).float().mean()))
    baseline = json.loads(Path('checkpoints/ray-v10.3/summary.json').read_text())
    assert baseline['hashes']==r['hashes']
    r['effects'] = compare(baseline,r)
    torch.set_num_threads(1)
    r['ms'] = {}
    for k,m in [('current',net),('parent',Unified().load())]:
        elapsed = []
        for v in validation('RTE')[0][:276]:
            t = perf_counter()
            m.score([(v['premise'],v['hypothesis'])])
            elapsed.append((perf_counter()-t)*1000)
        r['ms'][k] = np.percentile(elapsed[20:],[50,95]).tolist()
    return r


def diagnostics():
    rows = list(cases())
    scores = json.loads((CKPT/'jev.json').read_text())
    out = {k:scores[k] for k in ('jev-1.14.0','jev-1.16.0','unified')}
    for arm in ('control','prism'):
        net = model(arm)
        p = torch.tensor(net.score([(r['context'],r['question']) for r in rows])).sigmoid().numpy()
        out[arm] = stats(p,rows)
        report = plans(net)
        (ROOT/f'{arm}-plans.json').write_text(json.dumps(report,indent=2))
        print(arm,report['selection'],flush=True)
    for k,item in out.items():
        p = np.array(item['scores'])
        item['ordered'] = int((p[::2]>p[1::2]).sum())
        print(k,item['accuracy'],item['paired'],item['ordered'],flush=True)
    (ROOT/'jev.json').write_text(json.dumps(out,indent=2))


def retention():
    from experiments.ray101_eval import band
    rows = json.loads(Path('runs/yesman/core102.json').read_text())
    out = {}
    for arm in ('control','prism'):
        probs = model(arm).judgment.rate([(JUDGE,r['q'],r['d']) for r in rows])
        out[arm] = sum(int(band(p)==band(r['jev'])) for p,r in zip(probs,rows,strict=True))
    (ROOT/'retention.json').write_text(json.dumps(dict(n=len(rows),agreement=out)))


if __name__=='__main__':
    torch.set_num_threads(4)
    diagnostics()
    from experiments.ray103_report import build
    build(ROOT,Path("runs/ray104"),{"prism":"Core-10.4 + Prism","control":"Core-10.4 CE",
        "unified":"Core-10.3","jev-1.14.0":"Jev 1.14","jev-1.16.0":"Jev 1.16"},"prism","10.4")
    reports = {}
    for arm in ('prism','control'):
        r = reports[arm] = run(model(arm))
        (ROOT/f'{arm}.json').write_text(json.dumps(r,indent=2))
        print(arm,r['scores'],r['effects']['macro'],flush=True)
    (ROOT/'effects.json').write_text(json.dumps(compare(reports['control'],reports['prism']),indent=2))
    if Path('runs/yesman/core102.json').exists():
        retention()
