"""One thousand typed test outcomes. Separate published and locally measured arms."""
from experiments.ray17_data import ROOT,OUT,read,sha256,np,json,TASKS,TYPES,choice,mosaic
from experiments.ray162_s1mb import SETS
from experiments.ray16_eval import softmax


def references():
    path = ROOT.parent/'ray162/view.json'
    assert sha256(path.read_bytes()).hexdigest()==read(OUT.parent/'ray-v16.2/references.json')['sha256']
    data = read(path)['payload']
    names = ('typesafe__jev_1_13','PelaAI__KnowLine-4B-Gen5','bespokelabs__Bespoke-Nimble-9B-v3','openjev__openjev_27b_bf16')
    result = {}
    for i,model in enumerate(data['models']):
        if model['run_id'] not in names:
            continue
        scores = {}
        for r in data['results']:
            if r['model']!=i or r['status']!='complete':
                continue
            b = data['benchmarks'][r['benchmark']]
            scores[b['id']] = r['metrics'][b['primary_metric']]
        keys = [k.replace('_','-')+'-'+('choice' if j<6 else 'noul' if j<8 else 'score')+'-test-v1'
                for j,k in enumerate(TASKS)]
        if all(k in scores for k in keys):
            ordered = [scores[k] for k in keys]
            result[model['run_id']] = dict(by_task=dict(zip(TASKS,ordered)),choice=np.mean(ordered[:6]),
                noul=np.mean(ordered[6:8]),score=np.mean(ordered[8:]))
    return result


def error(kind,p,y):
    if kind=='choice':
        return float(p.argmax()==y)
    if kind=='noul':
        return float((p[0]-(y==0))**2)
    return float(abs(p@np.arange(len(p))-y)/(len(p)-1))


def delta(a,b,size):
    raw = (a-b).reshape(-1,size)
    rng = np.random.default_rng(17)
    draws = np.mean([rng.choice(x,(5000,size)).mean(1) for x in raw],axis=0)
    return dict(mean=raw.mean(),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                higher=int((a>b).sum()),lower=int((a<b).sum()))


def evaluate():
    for name,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==digest
    new = mosaic()
    old = read('runs/ray162/external.json')
    cases = new+[choice(d,q,o,y) for _,d,q,o,y in old]
    assert sha256(json.dumps(cases).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    stats = read(OUT/'training.json')
    result,values = {},{}
    for arm,raw in read(OUT/'predictions.json').items():
        z = np.asarray(raw)
        assert z.shape==(1640,10) and np.isfinite(z).all()
        temp = stats['temps'].get(arm,[1.,1.,1.])
        ps = [softmax(x[:len(o)]/temp[TYPES.index(kind)]) for x,(kind,d,q,o,y) in zip(z,cases,strict=True)]
        v = np.array([error(r[0],p,r[-1]) for r,p in zip(cases,ps)])
        values[arm] = v
        conf = np.array([p.max() for p in ps[:600]])
        bins = np.minimum((conf*10).astype(int),9)
        result[arm] = dict(by_task=dict(zip(TASKS,v[:1000].reshape(-1,100).mean(1))),
            choice=v[:600].mean(),noul=v[600:800].mean(),score=v[800:1000].mean(),retention=v[1000:].mean(),
            ece=sum(abs((conf-v[:600])[bins==i].sum()) for i in range(10))/600)
    prev = read(OUT.parent/'ray-v16.2/predictions.json')['nimble']
    for k in SETS:
        assert read(OUT/'data.json')['sets'][k]==read(OUT.parent/'ray-v16.2/s1mb.json')['sets'][k]['sha256']
    legacy = np.array([error('choice',np.asarray(x[:len(r[3])]),r[-1]) for x,r in
                       zip(prev[-600:]+prev[:640],new[:600]+cases[1000:],strict=True)])
    assert legacy[:600].mean()==read(OUT.parent/'ray-v16.2/metrics.json')['s1mb']['nimble']['macro']
    result['nova162'] = dict(choice=legacy[:600].mean(),retention=legacy[600:].mean(),
            by_task=dict(zip(SETS,legacy[:600].reshape(-1,100).mean(1))))
    values['nova162'] = np.r_[legacy[:600],np.zeros(400),legacy[600:]]
    contrasts = {}
    for a,b in [('distilled_twice',k) for k in values if k!='distilled_twice']+[
                 ('base_twice','base_once'),('gold_twice','gold_once'),('distilled_once','gold_once')]:
        contrasts[a+'-'+b] = {key:delta(values[a][s],values[b][s],size) for key,s,size in [
            ('choice',slice(600),100),('noul',slice(600,800),100),('score',slice(800,1000),100),
            ('retention',slice(1000,None),80)] if b!='nova162' or key in ('choice','retention')}
    baselines = dict(uniform=np.mean([1/len(r[3]) for r in new[:600]]),
                     majority_position=np.mean([np.bincount(g).max()/100 for g in
                     np.array([r[-1] for r in new[:600]]).reshape(6,100)]))
    report = dict(measured=result,published=references(),contrasts=contrasts,baselines=baselines)
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
