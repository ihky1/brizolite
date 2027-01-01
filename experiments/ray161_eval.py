"""Offline primary, retention and counterfactual panels."""
from experiments.ray161_data import ROOT,OUT,read,sha256,np,json,test_rows,normalize
from experiments.ray16_eval import panel,contrast,calibrated_score,difference,softmax


def inputs():
    raw = (ROOT/'external.json').read_bytes()
    fresh = json.loads(raw)
    cache = read(OUT/'jev.json')
    assert cache['model']=='jev-1.16.0'
    assert sha256(raw).hexdigest()==cache['digest']==read(OUT/'external.json')['digest']
    old = test_rows()
    assert sha256(json.dumps(fresh+old).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    keys = {normalize(d or q) for t,d,q,o,y in fresh}
    assert len(keys)==640 and not keys.intersection(normalize(d or q) for t,d,q,o,y in old)
    prior,answers,probes = panel()
    return fresh,list(zip(cache['p'],cache['choice'],strict=True)),prior,answers,probes


def compare(rows,answers,logits):
    assert len(rows)==len(answers)
    stats,hits = {},{}
    for k in ['jev',*logits]:
        if k=='jev':
            p = [np.array(a)/sum(a) for a,j in answers]
            choices = np.array([j for a,j in answers])
        else:
            p = [softmax(x[:len(r[3])]) for x,r in zip(logits[k],rows,strict=True)]
            choices = np.array([a.argmax() for a in p])
        assert all(len(a)==len(r[3]) and 0<=j<len(a) for a,r,j in zip(p,rows,choices,strict=True))
        stats[k],hits[k] = calibrated_score(rows,p,choices)
        del stats[k]['mrpc_yes'],stats[k]['wic_yes']
    for i in range(0,len(rows),80):
        key = rows[i][0]
        before = hits['nova16'][i:i+80]
        after = hits['combined'][i:i+80]
        stats['combined'].setdefault('transitions',{})[key] = dict(
            fixed=int((after>before).sum()),lost=int((after<before).sum()),
            retained=int((before*after).sum()))
    diff = {}
    for a,b in [('combined','nova16'),('combined','jev'),('nova16','jev'),('combined','gold'),
                ('gold','nova16'),('gold','jev'),('protect','nova16'),('distill','nova16'),
                ('combined','protect'),('combined','distill'),('protect','gold'),('distill','gold')]:
        diff[a+'-'+b] = difference(hits[a],hits[b])
    for key in ('combined','gold','distill','protect'):
        stats[key]['preserved_fraction'] = float(hits[key][hits['nova16']==1].mean())
        stats[key]['recovered_fraction'] = float(hits[key][hits['nova16']==0].mean())
    return dict(models=stats,delta=diff,uniform=np.mean([1/len(r[3]) for r in rows]),
                majority_position=np.mean([np.bincount(block).max()/80 for block in
                np.asarray([r[-1] for r in rows]).reshape(-1,80)]))


def evaluate():
    for name,h in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==h
    rows,answers,old,past,probes = inputs()
    arms = read(OUT/'training.json')['arms']
    z = {k:np.asarray(v)/arms[k]['temperature'] for k,v in read(OUT/'predictions.json').items()}
    assert all(v.shape==(3840,6) and np.isfinite(v).all() for v in z.values())
    report = dict(fresh=compare(rows,answers,{k:v[:640] for k,v in z.items()}),
                  retention=compare(old,past,{k:v[640:3200] for k,v in z.items()}))
    for k,i in [('probe151',0),('probe153',320)]:
        report[k] = {m:contrast(probes[i:i+320],v[3200+i:3520+i]) for m,v in z.items()}
    for name,sl in [('focus',slice(0,240)),('other',slice(240,640))]:
        report[name] = compare(rows[sl],answers[sl],{k:v[sl] for k,v in z.items()})
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
