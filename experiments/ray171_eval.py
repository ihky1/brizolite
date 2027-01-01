"""Recompute paired metrics from locally held labels."""
from experiments.ray171_data import OUT, PRIOR, FAMILIES, read, sha256, json, np, TYPES, mosaic, choice, transfer
from experiments.ray17_eval import TASKS, error, delta


def summary(correct,answers):
    hit = correct.reshape(-1,3)
    pred = answers.reshape(-1,3)
    return dict(accuracy=hit.mean(),original=hit[:,0].mean(),paraphrase=hit[:,1].mean(),
                changed=hit[:,2].mean(),all_three=hit.prod(1).mean(),
                both_phrasings=(hit[:,0]*hit[:,1]).mean(),both_facts=(hit[:,0]*hit[:,2]).mean(),
                rephrase_flip=np.mean(pred[:,0]!=pred[:,1]),fact_flip=np.mean(pred[:,0]!=pred[:,2]))


def calibration(p,y):
    correct = p.argmax(1)==y
    conf = p.max(1)
    bins = np.minimum((conf*10).astype(int),9)
    return dict(confidence=conf.mean(),nll=-np.log(p[np.arange(len(y)),y].clip(1e-30)).mean(),
                ece=sum(abs((conf-correct)[bins==i].sum()) for i in range(10))/len(conf))


def prob(z,rows,temp):
    width = np.array([len(row[3]) for row in rows])
    scales = np.array([temp[TYPES.index(row[0])] for row in rows])
    logits = np.where(np.arange(10)<width[:,None],z/scales[:,None],-np.inf)
    p = np.exp(logits-logits.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def evaluate():
    for name,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==digest
    fresh = transfer()
    rows = mosaic()+[choice(d,q,o,y) for _,d,q,o,y in read('runs/ray162/external.json')]+fresh
    assert sha256(json.dumps(rows).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    stats = read(OUT/'training.json')
    pred = read(OUT/'predictions.json')
    assert set(pred)=={'know','nova17','once','twice','adaptive'}
    again = np.array(stats['reread'])
    assert np.array_equal(np.where(again[:,None],pred['twice'],pred['once']),pred['adaptive'])
    y = np.array([row[-1] for row in rows])
    result = {}
    values = {}
    archived = read(PRIOR/'predictions.json')
    for arm,raw in pred.items():
        z = np.asarray(raw)
        assert z.shape==(3080,10) and np.isfinite(z).all()
        p = prob(z,rows,stats['temps'].get(arm,[1]*3))
        unscaled = prob(z,rows,[1]*3)
        v = np.array([error(r[0],x[:len(r[3])],r[-1]) for x,r in zip(p,rows,strict=True)])
        answers = p.argmax(1)
        vnew = v[1640:]
        result[arm] = dict(by_task=dict(zip(TASKS,v[:1000].reshape(-1,100).mean(1))),
            choice=v[:600].mean(),noul=v[600:800].mean(),score=v[800:1000].mean(),retention=v[1000:1640].mean(),
            fresh=summary(vnew,answers[1640:]),families={
              key:summary(vnew[i*240:(i+1)*240],answers[1640+i*240:1640+(i+1)*240]) for i,key in enumerate(FAMILIES)},
            calibration={key:dict(raw=calibration(unscaled[s],y[s]),scaled=calibration(p[s],y[s]))
                         for key,s in [('choice',slice(600)),('fresh',slice(1640,None))]})
        if arm in ('nova17','know'):
            old = archived['distilled_twice' if arm=='nova17' else 'know']
            result[arm]['archive_top1_changes'] = int(sum(answers[:1640]!=np.argmax(old,1)))
        values[arm] = dict(choice=v[:600],noul=v[600:800],score=v[800:1000],retention=v[1000:1640],
                           fresh=vnew.reshape(-1,3).mean(1),all_three=vnew.reshape(-1,3).prod(1))
    contrasts = {}
    for a,b in [('adaptive',b) for b in values if b!='adaptive']+[('know','nova17'),('twice','nova17')]:
        contrasts[a+'-'+b] = {key:delta(val,values[b][key],80 if key in ('retention','fresh','all_three') else 100)
                               for key,val in values[a].items()}
    # Post-hoc diagnostic. Both predictions exist even if the router skipped the second read.
    diagnostic = {}
    for key,s in [('fresh',slice(1640,None)),('choice',slice(600))]:
        a,b = [np.argmax(pred[mode],1)[s]==y[s] for mode in ('once','twice')]
        skip = ~again[s]
        diagnostic[key] = dict(skipped=int(skip.sum()),missed_fixes=int(sum(skip & ~a & b)),
            avoided_losses=int(sum(skip & a & ~b)),reread_fixes=int(sum(~skip & ~a & b)),
            reread_losses=int(sum(~skip & a & ~b)))
    report = dict(diagnostic=diagnostic,measured=result,contrasts=contrasts,unhandled=0,
        published=read(PRIOR/'metrics.json')['published'],reread=dict(overall=again.mean(),fresh=again[1640:].mean(),
        s1mb=again[:1000].mean(),retention=again[1000:1640].mean()),
        baselines=dict(uniform=np.mean([1/len(r[3]) for r in fresh]),
            majority=np.mean([np.bincount(g).max()/240 for g in y[1640:].reshape(6,240)])))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
