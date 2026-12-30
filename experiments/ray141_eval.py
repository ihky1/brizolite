"""Paired evaluation on identical held-out contexts."""
from experiments.ray141_data import OUT, ROOT, SOURCES, read, sha256, np, json
from experiments.ray14_eval import retention,TASKS
from collections import Counter


def measure(cases,probs,picks):
    metrics = []
    for (_,_,_,opts,y),p,pick in zip(cases,probs,picks,strict=True):
        p = np.asarray(p)
        assert len(opts)==len(p) and 0<=pick<len(p) and np.all(p>=0) and abs(p.sum()-1)<.05
        p = p/p.sum()
        metrics.append([pick==y,((p-np.eye(len(p))[y])**2).sum(),p[pick],1/len(p)])
    a = np.array(metrics)
    def report(x):
        return dict(n=len(x),correct=int(x[:,0].sum()),accuracy=x[:,0].mean(),brier=x[:,1].mean(),
                    confidence=x[:,2].mean(),chance=x[:,3].mean())
    wrong = {k:Counter(opts[pick] for (task,d,q,opts,y),pick in zip(cases,picks)
                       if task==k and pick!=y) for k in ('news','trec')}
    return dict(total=report(a),wrong_labels=wrong,tasks={k:report(a[[r[0]==k for r in cases]]) for k in SOURCES}),a[:,0]


def delta(a,b):
    d = 100*(a-b).reshape(4,80)
    rng = np.random.default_rng(17)
    draws = np.mean([rng.choice(row,(5000,80)).mean(1) for row in d],axis=0)
    return dict(pp=d.mean(),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                wins=int((a>b).sum()),losses=int((a<b).sum()),both=int((a*b).sum()))


def main():
    data = read(OUT/'data.json')
    jev = read(OUT/'jev.json')
    assert data['digest']==jev['digest']==sha256((ROOT/'external.json').read_bytes()).hexdigest()
    cases = read(ROOT/'external.json')
    assert [r[0] for r in cases]==[k for k in SOURCES for _ in range(80)]
    out,hits = {},{}
    out['jev'],hits['jev'] = measure(cases,jev['p'],jev['choice'])
    inv = np.argsort(data['order'])
    assert np.array_equal(np.sort(inv),np.arange(sum(len(r[3]) for r in cases)))
    base = read('runs/ray125/local.json')
    y1 = np.array([y for t in TASKS for d,q,y in base[t]])
    y2 = np.array([y for t,g,ys in read('runs/ray13/local.json')[:160] for y in ys])
    for name,pred in read(OUT/'predictions.json').items():
        assert len(pred)==len(inv)+1280
        z = np.asarray(pred)[inv]
        probs = []
        for v in np.split(z,np.cumsum([len(r[3]) for r in cases])[:-1]):
            e = np.exp(v-v.max())
            probs.append(e/e.sum())
        out[name],hits[name] = measure(cases,probs,[p.argmax() for p in probs])
        p = 1/(1+np.exp(-np.asarray(pred[-1280:])))
        out[name].update(original=retention(p[:640],y1,False),rewrites=retention(p[640:],y2,True))
    out['effects'] = {a+'-'+b:delta(hits[a],hits[b]) for a,b in [
        ('combined','parent'),('combined','jev'),('combined','list'),('list','single'),
        ('visible','parent'),('combined','visible'),('single','parent')]}
    (OUT/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k in hits:
        r = out[k]
        print(k,r['total'],[v['correct'] for v in r['tasks'].values()],
              [r[t]['correct'] for t in ('original','rewrites') if t in r],r.get('rewrites',{}).get('exact_4'))
    print(out['effects'])


if __name__=='__main__':
    main()
