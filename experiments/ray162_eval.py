"""Offline evaluation. Published comparator aggregates never enter the training archive."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray162_data import ROOT,OUT,read,test_rows
from experiments.ray162_s1mb import rows,SETS
from experiments.ray16_eval import softmax,calibrated_score,contrast,difference


def metrics(cases,z):
    results,hits = {},{}
    for k,v in z.items():
        p = [softmax(x[:len(r[3])]) for x,r in zip(v,cases,strict=True)]
        results[k],hits[k] = calibrated_score(cases,p,np.array([a.argmax() for a in p]))
        del results[k]['wic_yes'],results[k]['mrpc_yes']
    pairs = [('nimble','gold'),('adaptive','gold'),('q35','gold'),('nimble','adaptive'),
             ('q35','adaptive'),('nimble','q35')]
    if 'teacher_nimble' in z:
        pairs.append(('teacher_nimble','teacher_q35'))
    return dict(models=results,delta={a+'-'+b:difference(hits[a],hits[b]) for a,b in pairs},
                uniform=np.mean([1/len(r[3]) for r in cases]),
                majority_position=np.mean([np.bincount(block).max()/80
                    for block in np.array([r[-1] for r in cases]).reshape(-1,80)]))


def mosaic(cases,z):
    info = read(OUT/'s1mb.json')
    result = {}
    for key,v in z.items():
        correct = np.array([a[:len(r[3])].argmax()==r[-1] for r,a in zip(cases,v,strict=True)])
        result[key] = dict(macro=correct.mean(),by_task=dict(zip(SETS,correct.reshape(6,100).mean(1))))
    published = {k:info['sets'][k]['published_jev_113'] for k in SETS}
    result['published_jev_113'] = dict(macro=np.mean(list(published.values())),by_task=published)
    return result


def evaluate():
    for name,h in read(OUT/'checksums.json').items():
        assert sha256((OUT/name).read_bytes()).hexdigest()==h
    new = read(ROOT/'external.json')
    prior = read('runs/ray161/external.json')+test_rows()
    s1 = rows()
    assert sha256(json.dumps(new+prior+s1).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    stats = read(OUT/'training.json')
    raw = read(OUT/'predictions.json')
    scores = {k:np.asarray(raw[k])/v['temperature'] for k,v in stats['arms'].items()}
    assert all(v.shape==(5080,6) and np.isfinite(v).all() for v in scores.values())
    fresh = {k:v[:640] for k,v in scores.items()}
    for k in ('q35','nimble'):
        if 'teacher_'+k in raw:
            fresh['teacher_'+k] = np.asarray(raw['teacher_'+k])
    old = [(str(i//80)+'_'+r[0],*r[1:]) for i,r in enumerate(prior[:3200])]
    report = dict(fresh=metrics(new,fresh),retention=metrics(old,{k:v[640:3840] for k,v in scores.items()}),
                  s1mb=mosaic(s1,{k:v[4480:] for k,v in scores.items()}))
    for i,name in [(0,'probe151'),(320,'probe153')]:
        report[name] = {k:contrast(prior[3200+i:3520+i],v[3840+i:4160+i]) for k,v in scores.items()}
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
