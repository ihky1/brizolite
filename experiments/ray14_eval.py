"""Local-only scorer. No API and no model selection."""
from collections import defaultdict
from experiments.ray14_data import read, ROOT, OUT, TASKS, Path, sha256, np, json


def cached(version,pairs):
    cache = read('checkpoints/ray-v'+version+'/jev.json')
    assert cache['digest']==sha256(json.dumps(pairs).encode()).hexdigest()
    assert cache['model']=='jev-1.16.0'
    return np.array(cache['p'][:640])


def decision(z,y):
    p = np.exp(z-z.max())
    p /= p.sum()
    return [int(z.argmax()==y),1/len(z),float(((p-np.eye(len(z))[y])**2).sum()),
            int((z==z.max()).sum()>1),float(p.max())]


def score(z,labels):
    tasks = defaultdict(list)
    offset = 0
    for t,k,y in labels:
        tasks[t].append(decision(z[offset:offset+k],y))
        offset+=k
    assert offset==len(z)
    result = {}
    for t,rows in tasks.items():
        hit,chance,brier,ties,conf = np.asarray(rows).T
        result[t] = dict(n=len(hit),correct=int(hit.sum()),accuracy=hit.mean(),
                         chance=chance.mean(),brier=brier.mean(),ties=int(ties.sum()),confidence=conf.mean())
    return dict(by_task=result,macro={k:np.mean([r[k] for r in result.values()])
                for k in ('accuracy','chance','brier','confidence')})


REWRITES = ("bank","boolq","paws","sst")


def retention(p,y,grouped):
    assert p.shape==y.shape==(640,)
    hits = (p>.5)==y
    report = dict(correct=int(hits.sum()),accuracy=hits.mean(),brier=((p-y)**2).mean(),
                  by_task=dict(zip(REWRITES if grouped else TASKS,hits.reshape(4,160).mean(1))))
    if grouped:
        report['exact_4'] = int(hits.reshape(-1,4).all(1).sum())
        report['paired'] = hits.reshape(-1,2).all(1).mean()
    else:
        for i in (0,3):
            report[TASKS[i]+'_both'] = hits[160*i:160*(i+1)].reshape(-1,2).all(1).mean()
    return report


def main():
    for path,digest in read(OUT/'data.json')['frozen'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    local = read(ROOT/'local.json')
    order = np.asarray(local['order'])
    assert np.array_equal(np.sort(order),np.arange(len(order)))
    base = read('runs/ray125/local.json')
    newer = read('runs/ray13/local.json')
    assert all(t==REWRITES[i//40] for i,(t,g,y) in enumerate(newer[:160]))
    y1 = np.array([y for t in TASKS for d,q,y in base[t]])
    y2 = np.array([y for t,g,ys in newer[:160] for y in ys])
    jev1 = cached('12.5',[(d,q) for t in TASKS for d,q,y in base[t]])
    jev2 = cached('13',[p for t,g,y in newer for p in g])
    hits = {'jev':((jev1>.5)==y1,(jev2>.5)==y2)}
    out = {'jev':dict(original=retention(jev1,y1,False),rewrites=retention(jev2,y2,True))}
    for name,pred in read(OUT/'predictions.json').items():
        z = np.asarray(pred)[np.argsort(order)]
        assert np.isfinite(z).all() and len(pred)==len(order)
        p = 1/(1+np.exp(-z[-1280:]))
        hits[name] = ((p[:640]>.5)==y1,(p[640:]>.5)==y2)
        out[name] = dict(transfer=score(z[:-1280],local['labels']),
                         original=retention(p[:640],y1,False),rewrites=retention(p[640:],y2,True))
    def vector(name):
        return np.array([v['accuracy'] for v in out[name]['transfer']['by_task'].values()])
    out['paired_pp'] = {}
    for name in ('parent','independent'):
        diff = 100*(vector('relative')-vector(name))
        draws = np.random.default_rng(17).choice(diff,(5000,len(diff))).mean(1)
        out['paired_pp'][name] = dict(mean=diff.mean(),ci95=np.percentile(draws,[2.5,97.5]).tolist())
    for i,panel in enumerate(('original','rewrites')):
        rng = np.random.default_rng(17)
        effects = {}
        for name in ('parent','independent','jev'):
            delta = 100*(hits['relative'][i].astype(float)-hits[name][i])
            draws = []
            for t,block in enumerate(delta.reshape(4,160)):
                group = 4 if i else (2 if t in (0,3) else 1)
                means = block.reshape(-1,group).mean(1)
                draws.append(rng.choice(means,(5000,len(means))).mean(1))
            effects[name] = dict(mean=delta.mean(),ci95=np.percentile(np.mean(draws,0),[2.5,97.5]).tolist())
        out['paired_pp'][panel] = effects
    print(json.dumps(out,indent=2))
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
