"""Offline matched scoring. Resample rules rather than correlated steps."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray124_data import ROOT, OUT, trajectories, prompts
from experiments.ray111_jev import payload
from experiments.ray12_eval import read, panels, stats, effect, compare, sigmoid, test_sets
from experiments.ray11_analysis import calibration


def metric(p,y):
    p = np.asarray(p).reshape(128,5)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    ok = (p>.5)==y
    by_rule = ok.all(1).reshape(8,16).mean(1)
    return dict(**calibration(p.flatten(),y.flatten()),complete=effect(by_rule),
                by_rule=by_rule.tolist(),by_step=ok.mean(0).tolist(),
                by_domain=ok.reshape(32,4,5).mean((0,2)).tolist(),
                both_adjacent=int((ok[:,1:]&ok[:,:-1]).sum()),
                recall=[float(ok[y==k].mean()) for k in (0,1)])


def live(y):
    if not (ROOT/'jev.jsonl').exists():
        cache = read(OUT/'jev.json')
        assert cache['digest']==sha256(json.dumps(prompts()).encode()).hexdigest()
        assert cache['model']=='jev-1.16.0'
        return dict(text=metric(cache['p'],y),tokens=cache['tokens'],network_ms=cache['network_ms'])
    responses = sorted(map(json.loads,(ROOT/'jev.jsonl').read_text().splitlines()),key=lambda r:r['i'])
    pairs = prompts()
    assert len(responses)==len(pairs)==640
    for i,r in enumerate(responses):
        assert r['i']==i and r['request']==payload(*pairs[i])
    p = [r['p'] for r in responses]
    timing = np.percentile([r['seconds']*1000 for r in responses],[50,95]).tolist()
    tokens = sum(r['tokens'] for r in responses)
    (OUT/'jev.json').write_text(json.dumps(dict(model=responses[0]['request']['model'],p=p,
        digest=sha256(json.dumps(pairs).encode()).hexdigest(),tokens=tokens,network_ms=timing)))
    for i in [0,1,4,79,159,639]:
        print(i,round(p[i],4),y.flatten()[i])
    return dict(text=metric(p,y),tokens=tokens,network_ms=timing)


def main():
    groups = list(trajectories(True))
    y = np.array([ys for _,_,_,ys in groups])
    gold = y[:,1:]
    pairs,labels = test_sets()
    pairs['probe'] = [p for a,b,_,_ in groups for p in a+b]
    manifest = read(OUT/'data.json')
    for key,rows in pairs.items():
        assert sha256(json.dumps(rows).encode()).hexdigest()==manifest[key]['digest']
    scores = {'jev':live(gold),'copy_gold_start':dict(text=metric(np.repeat(y[:,:1],5,axis=1),gold))}
    for arm in ('control','joint','disabled','forced','adaptive'):
        z = {k:np.asarray(v) for k,v in read(OUT/f'{arm}.json').items()}
        assert all(np.isfinite(v).all() for v in z.values())
        probe = sigmoid(z['probe']).reshape(-1,11)
        r = dict(text=metric(probe[:,6:],gold),resolved=metric(probe[:,1:6],gold),
                 panels=panels(z,labels),transfer=stats(sigmoid(z['transfer'])),fresh=stats(sigmoid(z['fresh'])))
        for key in ('transfer','fresh'):
            r[key].pop('scores')
        for k in ('rollout','wrong'):
            if k in z:
                r[k] = metric(sigmoid(z[k]),gold)
        if 'gate' in z:
            g = z['gate'].reshape(-1,11)[:,6:]
            r['simulated'] = int((g>=.5).sum())
            direct = np.array(read(OUT/'disabled.json')['probe']).reshape(-1,11)[:,6:]
            forced = np.array(read(OUT/'forced.json')['probe']).reshape(-1,11)[:,6:]
            assert np.array_equal(np.where(g>=.5,forced,direct)>0,probe[:,6:]>.5)
            r['changed_answers'] = int(((direct>0)!=(probe[:,6:]>.5)).sum())
        scores[arm] = r
    for arm,r in scores.items():
        r['effects'] = {}
        for ref,b in scores.items():
            if ref==arm:
                continue
            entry = dict(complete=effect(np.subtract(r['text']['by_rule'],b['text']['by_rule'])))
            if 'panels' in b and 'panels' in r:
                entry['macro'] = compare(b['panels'],r['panels'])['macro']
            r['effects'][ref] = entry
    for name,r in scores.items():
        r.get('panels',{}).pop('hits',None)
        print(name,[(k,round(r[k]['accuracy']*640),round(r[k]['complete']['delta']*128))
                    for k in ('text','resolved','rollout','wrong') if k in r],r.get('panels',{}).get('macro'))
    from experiments.ray124_updates import apply_updates
    normalized = [(apply_updates(d),q) for d,q in prompts()]
    assert normalized==[p for states,_,_,_ in groups for p in states[1:]]
    scores['posthoc_inventory'] = dict(n=len(normalized),identical_to_resolved=True,
        digest=sha256(json.dumps(normalized).encode()).hexdigest(),text=scores['adaptive']['resolved'])
    (OUT/'summary.json').write_text(json.dumps(scores,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
