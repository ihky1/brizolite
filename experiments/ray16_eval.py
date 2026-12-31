"""Recompute all metrics from frozen predictions and the local public panels."""
from experiments.ray16_pack import OUT,ROOT,read,sha256,json,np,test_rows
from experiments.ray153_eval import interventions,calibrated_score,difference,softmax

VERSIONS = ('15.3','15.2','15','14.5','14.4','14.3','14.2','14.1')


def panel():
    rows = test_rows()
    assert sha256(json.dumps(rows).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    cases,answers = [],[]
    for v in VERSIONS:
        short = v.replace('.','')
        file = ROOT.parent/f'ray{short}'/'external.json'
        cache = read(OUT.parent/f'ray-v{v}'/'jev.json')
        assert cache['model']=='jev-1.16.0'
        assert sha256(file.read_bytes()).hexdigest()==cache['digest']
        assert len(cache['p'])==len(cache['choice'])==len(read(file))==320
        cases.extend([(short+'_'+k,d,q,o,y) for k,d,q,o,y in read(file)])
        answers.extend(zip(cache['p'],cache['choice'],strict=True))
    assert len({(d,q,tuple(sorted(o))) for k,d,q,o,y in cases})==2560
    return cases,answers,rows[2560:]


def latency():
    ms = []
    for v in VERSIONS:
        file = ROOT.parent/f"ray{v.replace('.','')}"/'jev.jsonl'
        records = [json.loads(line) for line in file.read_text().splitlines()]
        assert sorted(r['i'] for r in records)==list(range(320))
        cache = read(OUT.parent/f'ray-v{v}'/'jev.json')
        assert all(r['choice']==cache['choice'][r['i']] for r in records)
        ms.extend(1000*r['seconds'] for r in records)
    return dict(model='jev-1.16.0',n=len(ms),network_ms=np.percentile(ms,[50,95]).tolist())


def summary(cases,p,picks):
    assert all(len(a)==len(r[3]) and 0<=j<len(a) for r,a,j in zip(cases,p,picks,strict=True))
    stats,h = calibrated_score(cases,p,np.array(picks))
    del stats['wic_yes'],stats['mrpc_yes']
    tasks = np.array([r[0].split('_',1)[1] for r in cases])
    stats['by_family'] = {k:h[tasks==k].mean() for k in sorted(set(tasks))}
    stats['macro24'] = np.mean(list(stats['by_family'].values()))
    stats['recent640'] = h[:640].mean()
    stats['retention1920'] = h[640:].mean()
    return stats,h


def contrast(rows,z):
    result = interventions(rows,z)
    gold = np.array([r[-1] for r in rows]).reshape(-1,2,2)
    pred = np.array([a[:len(r[3])].argmax() for r,a in zip(rows,z,strict=True)]).reshape(-1,2,2)
    changed = gold[:,0]!=gold[:,1]
    result.update(change_pairs=int(changed.sum()),
                  changed_correct=int(((pred==gold).all(1)&changed).sum()))
    return result


def evaluate():
    for k,h in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==h
    cases,answers,probes = panel()
    results,hits = {},{}
    results['jev'],hits['jev'] = summary(cases,[np.array(p)/sum(p) for p,j in answers],
                                         [j for p,j in answers])
    for key,meta in read(OUT/'training.json')['arms'].items():
        # The Nova-16 calibration rows appeared in the original Nova-15 training set.
        temp = (read(OUT.parent/'ray-v15/training.json')['direct']['final_T']
                if key=='nova15' else meta['temperature'])
        z = np.asarray(read(OUT/(key+'.json')))/temp
        assert z.shape==(3200,6) and np.isfinite(z).all()
        p = [softmax(x[:len(r[3])]) for x,r in zip(z[:2560],cases,strict=True)]
        stats,hits[key] = summary(cases,p,[a.argmax() for a in p])
        stats["temperature_used"] = temp
        for start,name in [(0,'probe151'),(320,'probe153')]:
            stats[name] = contrast(probes[start:start+320],z[2560+start:2880+start])
        results[key] = stats
    pairs = [(k,'jev') for k in results if k!='jev']
    pairs += [('ray'+s,'base'+s) for s in ('0.6B','1.7B','4B')]
    pairs += [(k+a,k+b) for k in ('ray','base') for a,b in [('1.7B','0.6B'),('4B','1.7B'),('4B','0.6B')]]
    pairs += [(k,'nova15') for k in ('ray0.6B','ray1.7B','ray4B','base0.6B')]
    delta = {a+'-'+b:difference(hits[a],hits[b]) for a,b in pairs}
    gold = np.array([r[-1] for r in cases]).reshape(-1,80)
    report = dict(results=results,delta=delta,
                  uniform=np.mean([1/len(r[3]) for r in cases]),
                  majority_position=np.mean([np.bincount(block).max()/80 for block in gold]))
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate()
