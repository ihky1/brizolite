"""Rescore three panels locally with task-stratified paired uncertainty."""
from experiments.ray143_data import ROOT, OUT, read, sha256, np, json
from experiments.ray142_eval import measure


def paired(a,b):
    d = 100*(a-b).reshape(-1,80)
    rng = np.random.default_rng(17)
    draws = np.mean([rng.choice(row,(5000,80)).mean(1) for row in d],axis=0)
    return dict(pp=d.mean(),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                wins=int((a>b).sum()),losses=int((a<b).sum()),both=int((a*b).sum()))


def effects(hits):
    return {name:paired(hits['preserved'],v) for name,v in hits.items() if name!='preserved'}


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
    for task in ('wic','mrpc'):
        yes = np.array([opts[y]=='Yes' for t,d,q,opts,y in cases if t==task])
        if not len(yes):
            continue
        for name,h in hits.items():
            ok = h[[t==task for t,d,q,opts,y in cases]].astype(bool)
            stats[name]['tasks'][task].update(yes_correct=int(ok[yes].sum()),
                no_correct=int(ok[~yes].sum()),yes_predictions=int((ok==yes).sum()))
    stats['effects'] = effects(hits)
    return stats,hits


def main():
    for path,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/path).read_bytes()).hexdigest()==digest
    preds = read(OUT/'predictions.json')
    result = {}
    old = []
    for key,run,ver in [('new','ray143','14.3'),('previous','ray142','14.2'),('original','ray141','14.1')]:
        result[key],hits = panel(ROOT.parent/run,OUT.parent/('ray-v'+ver),preds)
        if key!='new':
            old.append(hits)
    assert not any(preds.values())
    hits = {k:np.concatenate([a[k] for a in old]) for k in old[0]}
    result['retention'] = {k:dict(n=len(v),correct=int(v.sum()),accuracy=v.mean(),
        brier=np.mean([result[t][k]['total']['brier'] for t in ('previous','original')])) for k,v in hits.items()}
    result['retention']['effects'] = effects(hits)
    for k in hits:
        scores = [result[t][k]['total']['correct'] for t in ('original','previous','new')]
        print(k,scores,result['retention'][k],[v['correct'] for v in result['new'][k]['tasks'].values()])
    print(result['retention']['effects'],result['new']['effects'])
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
