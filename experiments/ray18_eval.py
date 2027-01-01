"""Paired local evaluation. Preserve each counterfactual triple when resampling."""
from experiments.ray18_data import OUT, PRIOR, HARD, read, sha256, json, np, evaluation
from experiments.ray171_eval import summary, calibration, prob, delta, error, TASKS

SPLITS = [slice(1640+i*180,1820+i*180) for i in range(4)]+[slice(2360,2480),slice(2480,2600)]


def families(values):
    return [values[s].reshape(-1,3).mean(1) if i<4 else values[s] for i,s in enumerate(SPLITS)]


def paired(a,b):
    rng = np.random.default_rng(18)
    groups = families(a-b)
    draws = np.mean([rng.choice(x,(5000,len(x))).mean(1) for x in groups],axis=0)
    return dict(mean=np.mean([x.mean() for x in groups]),ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                gained=int(sum(a[1640:]>b[1640:])),lost=int(sum(a[1640:]<b[1640:])))


def evaluate():
    rows = evaluation()
    assert sha256(json.dumps(rows).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    for name,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==digest
    labels = np.array([r[-1] for r in rows])
    metrics,values = {},{}
    for key in ('base','know'):
        training = read(OUT/(key+'-training.json'))
        pred = read(OUT/(key+'-predictions.json'))
        assert set(pred)=={'control','noncausal','twice','causal'}
        for mode,raw in pred.items():
            name = key+'_'+mode
            z = np.asarray(raw)
            assert z.shape==(2600,10) and np.isfinite(z).all()
            p = prob(z,rows,training['temps'].get(mode,[1]*3))
            pred_y = p.argmax(1)
            unscaled = prob(z,rows,[1]*3)
            v = np.array([error(r[0],x[:len(r[3])],r[-1]) for x,r in zip(p,rows,strict=True)])
            values[name] = v
            scores = [g.mean() for g in families(v)]
            metrics[name] = dict(macro=np.mean(scores),synthetic=np.mean(scores[:4]),external=np.mean(scores[4:]),
                families=dict(zip(HARD,scores)),unhandled=0,choice=v[:600].mean(),noul=v[600:800].mean(),
                score=v[800:1000].mean(),retention=v[1000:1640].mean(),
                by_task=dict(zip(TASKS,v[:1000].reshape(-1,100).mean(1))),
                pairs=summary(v[1640:2360],pred_y[1640:2360]),
                by_intervention={task:summary(v[s],pred_y[s]) for task,s in zip(HARD[:4],SPLITS[:4])},
                calibration={panel:dict(raw=calibration(unscaled[s],labels[s]),scaled=calibration(p[s],labels[s]))
                  for panel,s in [('transfer',slice(1640,None)),('choice',slice(600))]})
    contrasts = {}
    for name,a in values.items():
        for other,b in values.items():
            if name==other or not (other.endswith('control') or
                (name.endswith('noncausal') and other.startswith(name.split('_')[0]))):
                continue
            d = dict(macro=paired(a,b))
            for metric,s,size in [('choice',slice(600),100),('noul',slice(600,800),100),('score',slice(800,1000),100),
                                  ('retention',slice(1000,1640),80),('external',slice(2360,None),120)]:
                d[metric] = delta(a[s],b[s],size)
            both = lambda v:v[1640:2360].reshape(-1,3).prod(1)
            d['all_three'] = delta(both(a),both(b),60)
            contrasts[name+'-'+other] = d
    chance = np.mean([np.mean([1/len(r[3]) for r in rows[s]]) for s in SPLITS])
    majority = np.mean([np.bincount(labels[s]).max()/len(labels[s]) for s in SPLITS])
    result = dict(measured=metrics,contrasts=contrasts,baselines=dict(uniform=chance,majority_position=majority),
                  published=read(PRIOR/'metrics.json')['published'])
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
