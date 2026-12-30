"""One aligned evaluation across generations. No network."""
from experiments.ray144_data import ROOT, OUT, read, sha256, np, json, ZipFile
from experiments.ray143_eval import paired


def difference(a,b):
    result = paired(a,b)
    by_task = 100*(a-b).reshape(-1,80).mean(1)
    draws = np.random.default_rng(17).choice(by_task,(5000,len(by_task))).mean(1)
    result['task_ci95'] = np.percentile(draws,[2.5,97.5]).tolist()
    result['tasks_won'] = int((by_task>0).sum())
    result['tasks_lost'] = int((by_task<0).sum())
    return result


def score(cases,probs,picks):
    y = np.array([r[-1] for r in cases])
    hits = (picks==y).astype(float)
    names = [r[0] for r in cases[::80]]
    assert len(set(names))==len(names) and [r[0] for r in cases]==[t for t in names for _ in range(80)]
    stats = dict(n=len(hits),correct=int(hits.sum()),accuracy=hits.mean(),
                 by_task=dict(zip(names,hits.reshape(-1,80).sum(1).astype(int).tolist())),
                 invalid=int((picks<0).sum()))
    if probs is not None:
        stats['brier'] = np.mean([((p-np.eye(len(p))[t])**2).sum() for p,t in zip(probs,y,strict=True)])
        stats['confidence'] = np.mean([p[j] for p,j in zip(probs,picks,strict=True)])
    for name in ('wic','mrpc'):
        ids = [i for i,r in enumerate(cases) if r[0]==name]
        stats[name+'_yes'] = sum(int(picks[i]>=0 and cases[i][3][picks[i]]=='Yes') for i in ids)
    return stats,hits


def softmax(z):
    p = np.exp(z-z.max())
    return p/p.sum()


def evaluate(cases,scores,jev,greedy):
    stats,hits = {},{}
    for k,probs in scores.items():
        stats[k],hits[k] = score(cases,probs,np.array([p.argmax() for p in probs]))
    stats['greedy'],hits['greedy'] = score(cases,None,np.array(greedy))
    stats['jev'],hits['jev'] = score(cases,[np.array(p)/sum(p) for p,j in jev],np.array([j for p,j in jev]))
    for k in ('qwen','adapted_letters','nova144'):
        a,b = k+'_one',k+'_reverse'
        stats[k]['both_orders_correct'] = int((hits[a]*hits[b]).sum())
        stats[k]['order_flips'] = sum(int(x.argmax()!=y.argmax()) for x,y in zip(scores[a],scores[b]))
    stats['effects'] = {k:difference(hits['nova144'],h) for k,h in hits.items() if k!='nova144'}
    stats['single_order_effect'] = difference(hits['nova144_one'],hits['qwen_one'])
    stats['legacy_effect'] = difference(hits['nova143'],hits['nova12'])
    return stats


def main():
    for k,v in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==v
    cases,jev = [],[]
    for ver in (144,143,142,141):
        file = ROOT.parent/f'ray{ver}'/'external.json'
        folder = OUT.parent/f'ray-v14.{ver%10}'
        cache = read(folder/'jev.json')
        assert cache['digest']==read(folder/'data.json')['digest']==sha256(file.read_bytes()).hexdigest()
        assert cache['model']=='jev-1.16.0'
        cases.extend(read(file))
        jev.extend(zip(cache['p'],cache['choice'],strict=True))
    with ZipFile(ROOT/'tokens.zip') as z:
        info = json.loads(z.read('meta.json'))
    widths = info['widths']
    assert widths==[len(r[3]) for r in cases] and len(jev)==len(cases)==1280
    letters = info['letters']
    preds = read(OUT/'predictions.json')
    greedy = [letters.index(t) if t in letters[:w] else -1 for t,w in zip(preds.pop('greedy_ids'),widths,strict=True)]
    scores = {}
    for k,v in preds.items():
        a = np.array(v)
        assert np.isfinite(a).all()
        if a.ndim==1:
            assert len(a)==sum(widths)
            scores[k] = [softmax(x) for x in np.split(a,np.cumsum(widths)[:-1])]
        else:
            scores[k] = [softmax(x[:w]) for x,w in zip(a,widths,strict=True)]
    out = {}
    for k,s in [('fresh',slice(320)),('history',slice(320,None))]:
        panel = evaluate(cases[s],{name:p[s] for name,p in scores.items()},jev[s],greedy[s])
        out[k] = panel
        for name,v in panel.items():
            if 'accuracy' in v:
                print(k,name,v['correct'],list(v['by_task'].values()),v['invalid'],v.get('order_flips'),
                      v['wic_yes']+v['mrpc_yes'],round(v.get('brier',0),3))
        print({m:panel['effects'][m] for m in ['nova12','nova143','qwen','jev']})
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
