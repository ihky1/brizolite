"""Unchanged Core-10 scorer and candidate sets, one multilingual backbone."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.ray10_eval import tasks,compare,panels,PRIMARY,evaluate_panel,validation,step
from experiments.ray_v103 import Unified,CKPT,alignment,transitions
from experiments.ray103_jev import cases,ROOT,LANG
from experiments.ray_v10 import Universal
from experiments.ray_v102 import Decision,JUDGE


def stats(p,rows):
    y = np.array([r['y'] for r in rows])
    assert len(p)==len(y) and np.isfinite(p).all()
    ok = (p>.5)==y
    pairs = ok.reshape(-1,2).all(1)
    groups = pairs.reshape(-1,4).mean(1)
    ci = np.random.default_rng(103).choice(groups,(5000,len(groups))).mean(1)
    return dict(accuracy=float(ok.mean()),paired=float(pairs.mean()),
                paired_ci=np.percentile(ci,[2.5,97.5]).tolist(),
                strict=float(((p[::2]>.6)&(p[1::2]<.4)).mean()),
                brier=float(((p-y)**2).mean()),scores=p.tolist(),
                languages=dict(zip(LANG,ok.reshape(-1,4,2).mean((0,2)).tolist())))


@torch.inference_mode()
def live(net):
    rows = list(cases())
    logs = list(map(json.loads,(ROOT/'jev.jsonl').read_text().splitlines()))
    result = {}
    for model in ('jev-1.14.0','jev-1.16.0'):
        records = {r['id']:r for r in logs if r['model']==model}
        result[model] = stats(np.array([records[r['id']]['p'] for r in rows]),rows)
        result[model].update(tokens=sum(r['tokens'] for r in records.values()),
                             network_ms=np.percentile([r['seconds']*1000 for r in records.values()],[50,95]).tolist())
    pairs = [(r['context'],r['question']) for r in rows]
    for key,m in [('ettin',Universal().load()),('unified',net)]:
        result[key] = stats(torch.tensor(m.score(pairs)).sigmoid().numpy(),rows)
    for k in ('e5','dual'):
        m = Decision(k).load()
        result[k] = stats(np.array(m.rate([(q,'',d) for d,q in pairs])),rows)
    result['unified_criterion'] = stats(np.array(net.judgment.rate([(q,'',d) for d,q in pairs])),rows)
    (CKPT/'jev.json').write_text(json.dumps(result,indent=2))


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    net = Unified().load()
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
    baseline = json.loads(Path('checkpoints/ray-v10/core10.json').read_text())
    assert baseline['hashes']==r['hashes']
    r['effects'] = compare(baseline,r)
    torch.set_num_threads(1)
    r['ms'] = {}
    for k,m in [('unified',net),('ettin',Universal().load())]:
        elapsed = []
        for v in validation('RTE')[0][:276]:
            t = perf_counter()
            m.score([(v['premise'],v['hypothesis'])])
            elapsed.append((perf_counter()-t)*1000)
        r['ms'][k] = np.percentile(elapsed[20:],[50,95]).tolist()
    (CKPT/'summary.json').write_text(json.dumps(r,indent=2))
    print(r['scores'],flush=True)


if __name__=='__main__':
    import sys
    if '--diagnostics' in sys.argv:
        torch.set_num_threads(3)
        net = Unified().load()
        live(net)
        rows = json.loads(Path('runs/yesman/core102.json').read_text())
        probs = net.judgment.rate([(JUDGE,r['q'],r['d']) for r in rows])
        diff = np.abs(np.array(probs)-[r['e5'] for r in rows])
        assert diff.max()<1e-5
        from experiments.ray101_baseline import ROOT as PRIVATE_ROOT
        sys.path.insert(0,str(PRIVATE_ROOT))
        import probe
        ctx = [r for r in rows if r['set']=='context']
        cats = net.categorize([r['q'] for r in ctx],probe.KIND_CRITERIA)
        (CKPT/'retention.json').write_text(json.dumps(dict(n=len(rows),max_difference=float(diff.max()),
            categories=len(ctx),matches=sum(r['kind']==v for r,v in zip(ctx,cats,strict=True)))))
    else:
        run()
