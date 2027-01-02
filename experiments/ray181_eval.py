"""Recompute matched comparisons without treating repeated seeds or paraphrases as independent."""
from experiments.ray181_data import OUT, PRIOR, FAMILIES, read, sha256, json, np, evaluation, triples
from experiments.ray18_eval import families, summary, calibration, prob, error, TASKS
from experiments.ray_v181 import SEEDS

FRESH = slice(2600,None)
SIM = slice(2600,3320)
PUBLIC = slice(3320,None)


def groups(a):
    # Reuse the four-triples/two-public-family layout of 18.
    return families(a[960:])


def ci(arrays):
    rng = np.random.default_rng(181)
    draws = np.mean([rng.choice(x,(5000,len(x))).mean(1) for x in arrays],axis=0)
    return dict(mean=np.mean([x.mean() for x in arrays]),ci95=np.percentile(draws,[2.5,97.5]).tolist())


def diagnostics(slots,roles,truth,acts):
    hit = slots==truth
    changed = np.any(truth[:,1:]!=truth[:,:-1],axis=2)
    same = (truth==truth[:,0:1]).all(2)
    direct = (roles==acts[:,:,1:]).all(2)
    swap = (acts[:,:,0]==8)&(roles==acts[:,:,1:][:,:,::-1]).all(2)
    exact = hit.all(2)
    return dict(binding=(direct|swap).mean(),slot_accuracy=hit[:,1:].mean(),
                slot_by_step={str(i):hit[:,i].mean() for i in range(7)},
                binding_by_step={str(i+1):(direct|swap)[:,i].mean() for i in range(6)},
                copy_slots=(truth[:,1:]==truth[:,:1]).mean(),
                final=exact[:,-1].mean(),all_steps=exact[:,1:].all(1).mean(),
                changed=exact[:,1:][changed].mean(),copy_final=same[:,-1].mean(),
                copy_all=same[:,1:].all(1).mean(),copy_changed=same[:,1:][changed].mean(),
                causal_pairs=exact[:,-1].reshape(-1,3)[:,[0,2]].all(1).mean())


def means(rows):
    if isinstance(rows[0],dict):
        return {key:means([r[key] for r in rows]) for key in rows[0]}
    return float(np.mean(rows))


def diffs(a,b):
    v = np.mean(a,axis=0)-np.mean(b,axis=0)
    all_three = lambda arm:np.mean([s[SIM].reshape(-1,3).prod(1) for s in arm],axis=0)
    return dict(macro=ci(groups(v)),external=ci(groups(v)[4:]),synthetic=ci(groups(v)[:4]),
                choice=ci(v[:600].reshape(6,100)),retention=ci(v[1000:1640].reshape(8,80)),
                prior=ci(families(v[:2600])),all_three=ci((all_three(a)-all_three(b)).reshape(4,60)))


def evaluate():
    rows = evaluation()
    assert sha256(json.dumps(rows).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    for name,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==digest
    labels = np.array([r[-1] for r in rows])
    truth,actions = [np.array(x) for x in list(zip(*triples()))[1:]]
    report = {}
    for key in ('base','know'):
        training = read(OUT/(key+'-training.json'))
        pred = read(OUT/(key+'-predictions.json'))
        diag = read(OUT/(key+'-diagnostics.json'))
        assert set(pred)=={'parent'}|{f'{arm}-{seed}' for arm in ('plain','prism') for seed in SEEDS}
        runs,values,answers = {},{},{}
        for arm,raw in pred.items():
            z = np.asarray(raw)
            assert z.shape==(3560,10) and np.isfinite(z).all()
            p = prob(z,rows,training['temps'][arm])
            unscaled = prob(z,rows,[1]*3)
            answers[arm] = p.argmax(1)
            v = np.array([error(r[0],x[:len(r[3])],r[-1]) for x,r in zip(p,rows,strict=True)])
            values[arm] = v
            scores = [g.mean() for g in groups(v)]
            m = dict(macro=np.mean(scores),synthetic=np.mean(scores[:4]),external=np.mean(scores[4:]),
                     families=dict(zip(FAMILIES,scores)),choice=v[:600].mean(),noul=v[600:800].mean(),
                     score=v[800:1000].mean(),retention=v[1000:1640].mean(),
                     prior=np.mean([g.mean() for g in families(v[:2600])]),
                     by_task=dict(zip(TASKS,v[:1000].reshape(-1,100).mean(1))),
                     pairs=summary(v[SIM],answers[arm][SIM]),
                     by_intervention={f:summary(x,y) for f,x,y in zip(FAMILIES[:4],
                           v[SIM].reshape(4,180),answers[arm][SIM].reshape(4,180))},
                     calibration={panel:dict(raw=calibration(unscaled[s],labels[s]),scaled=calibration(p[s],labels[s]))
                         for panel,s in [('transfer',FRESH),('choice',slice(600))]})
            if arm!='parent':
                slots,roles = [np.array(diag[arm][k]) for k in ('slots','roles')]
                assert slots.shape==truth.shape and roles.shape==actions[:,:,1:].shape
                m['world'] = diagnostics(slots,roles,truth,actions)
            runs[arm] = m
        names = {a:[f'{a}-{seed}' for seed in SEEDS] for a in ('plain','prism')}
        names['parent'] = ['parent']
        avg = {a:means([runs[v] for v in ns]) for a,ns in names.items()}
        paired = {}
        for a,b in [('prism','plain'),('prism','parent'),('plain','parent')]:
            paired[a+'-'+b] = diffs([values[v] for v in names[a]],[values[v] for v in names[b]])
        changes = {}
        for seed in SEEDS:
            a,b = f'prism-{seed}',f'plain-{seed}'
            changes[seed] = dict(fixed=int(sum(values[a][FRESH]>values[b][FRESH])),
                lost=int(sum(values[a][FRESH]<values[b][FRESH])),
                flipped=int(sum(answers[a][FRESH]!=answers[b][FRESH])))
        report[key] = dict(runs=runs,means=avg,contrasts=paired,changes=changes,unhandled=0)
    chance = np.array([1/len(r[3]) for r in rows])
    report['baselines'] = dict(uniform=np.mean([x.mean() for x in groups(chance)]),
        majority=np.mean([np.bincount(y).max()/len(y) for y in
                          list(labels[SIM].reshape(4,180))+list(labels[PUBLIC].reshape(2,120))]))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
