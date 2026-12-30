"""Rescore aligned raw predictions without Jev or GPU access."""
from experiments.ray142_data import ROOT, OUT, read, sha256, np, json, Counter
from experiments.ray141_eval import delta


def measure(cases,probs,picks):
    rows = []
    for (_,_,_,opts,y),p,pick in zip(cases,probs,picks,strict=True):
        p = np.asarray(p)
        assert len(opts)==len(p) and 0<=pick<len(p) and np.all(p>=0) and abs(p.sum()-1)<.05
        p = p/p.sum()
        rows.append([pick==y,((p-np.eye(len(p))[y])**2).sum(),p[pick],1/len(p)])
    a = np.array(rows)
    def report(x):
        return dict(n=len(x),correct=int(x[:,0].sum()),accuracy=x[:,0].mean(),brier=x[:,1].mean(),
                    confidence=x[:,2].mean(),chance=x[:,3].mean())
    tasks = {k:report(a[[r[0]==k for r in cases]]) for k in dict.fromkeys(r[0] for r in cases)}
    for k in ('poem','cola'):
        if k not in tasks:
            continue
        labels = [opts[y] if task==k else None for task,d,q,opts,y in cases]
        recall = {v:report(a[[item==v for item in labels]]) for v in sorted(set(labels)-{None})}
        tasks[k]['classes'] = recall
        tasks[k]['balanced_accuracy'] = np.mean([r['accuracy'] for r in recall.values()])
    assert len(tasks)==4 and all(v['n']==80 for v in tasks.values())
    return dict(total=report(a),tasks=tasks),a[:,0]


def panel(root,out,logits):
    cases = read(root/'external.json')
    jev = read(out/'jev.json')
    assert jev['digest']==read(out/'data.json')['digest']==sha256((root/'external.json').read_bytes()).hexdigest()
    stats,hits = {},{}
    stats['jev'],hits['jev'] = measure(cases,jev['p'],jev['choice'])
    widths = [len(r[3]) for r in cases]
    for name,pred in logits.items():
        p = []
        for v in np.split(np.asarray(pred[:sum(widths)]),np.cumsum(widths)[:-1]):
            e = np.exp(v-v.max())
            p.append(e/e.sum())
        stats[name],hits[name] = measure(cases,p,[v.argmax() for v in p])
        del pred[:sum(widths)]
    stats['effects'] = {a+'-'+b:delta(hits[a],hits[b]) for a,b in [
        ('distilled','single'),('distilled','combined'),('distilled','jev'),
        ('distilled','soft'),('distilled','set'),('set','hard'),('soft','hard'),('hard','single')]}
    stats['majority'] = {k:max(Counter(opts[y] for task,d,q,opts,y in cases if task==k).values())
                         for k in ('cola','poem') if any(r[0]==k for r in cases)}
    for k in hits:
        v = stats[k]
        print(k,[s['correct'] for s in v['tasks'].values()],v['total'])
    print(stats['majority'],stats['effects'])
    return stats


def main():
    for path,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/path).read_bytes()).hexdigest()==digest
    preds = read(OUT/'predictions.json')
    result = dict(new=panel(ROOT,OUT,preds),
                  retention=panel(ROOT.parent/'ray141',OUT.parent/'ray-v14.1',preds))
    assert not any(preds.values())
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
