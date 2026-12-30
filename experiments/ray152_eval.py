"""Compare frozen public cases and previous interventions without live API calls."""
from experiments.ray152_data import ROOT,OUT,read,sha256,json
from experiments.ray15_eval import panels,calibrated_score,softmax,difference,np
from experiments.ray151_eval import paired_probe
from experiments.ray151_data import probe
from experiments.ray152_pack import split


def evaluate():
    for k,h in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==h
    assert sha256(json.dumps(sum(split(),[])).encode()).hexdigest()==read(OUT/'data.json')['rows_sha256']
    cache = read(OUT/'jev.json')
    assert cache['model']=='jev-1.16.0'
    assert cache['digest']==read(OUT/'external.json')['digest']==sha256((ROOT/'external.json').read_bytes()).hexdigest()
    prior,oldjev = panels()
    rows = read(ROOT/'external.json')+prior
    jev = list(zip(cache['p'],cache['choice'],strict=True))+oldjev
    data = read(OUT/'predictions.json')
    converted,safe,weights = [np.asarray(data.pop(k)) for k in ('converted','safe','weights')]
    assert np.allclose(weights.sum(1),1) and np.all(safe<=converted)
    temp = read(OUT/'training.json')['temp']
    old = read(OUT.parent/'ray-v15/training.json')
    for k in ('direct','compat'):
        temp[k] = old[k]['final_T']
    report = {}
    for panel,s in [('fresh',slice(320)),('retention',slice(320,2240))]:
        results,hits = {},{}
        for key in [*data,'jev']:
            if key=='jev':
                p = [np.asarray(a)/sum(a) for a,j in jev[s]]
                picks = np.asarray([j for a,j in jev[s]])
            else:
                p = [softmax(np.asarray(x[:len(r[3])])/temp[key]) for x,r in zip(data[key][s],rows[s],strict=True)]
                picks = np.array([a.argmax() for a in p])
            v,hits[key] = calibrated_score(rows[s],p,picks)
            results[key] = {k:a for k,a in v.items() if not k.endswith('_yes')}
            print(panel,key,v['correct'],round(v['brier'],4),list(v['by_task'].values())[:4])
        effects = {k:difference(hits['routed'],h) for k,h in hits.items() if k!='routed'}
        effects['distilled_minus_hard'] = difference(hits['distilled'],hits['hard'])
        effects['distilled_minus_raw'] = difference(hits['distilled'],hits['raw'])
        report[panel] = dict(models=results,effects=effects,proposed=int(converted[s].sum()),
            accepted=int(safe[s].sum()),mean_weights=weights[s].mean(0).tolist(),
            chance=np.mean([1/len(r[3]) for r in rows[s]]),
            majority_position=np.mean([np.bincount([r[-1] for r in rows[s][i:i+80]]).max()/80
                                       for i in range(0,len(rows[s]),80)]))
    report['probe'] = {k:paired_probe(list(probe()),v[2240:]) for k,v in data.items()}
    report['probe_stats'] = dict(proposed=int(converted[2240:].sum()),accepted=int(safe[2240:].sum()),
                                  mean_weights=weights[2240:].mean(0).tolist())
    # Post-hoc diagnostic. Hold the scorer fixed and isolate the distribution veto.
    report['audit'] = {}
    all_rows = rows+list(probe())
    gold = np.array([r[-1] for r in all_rows])
    def hits(name):
        return np.array([np.argmax(a[:len(r[3])]) for a,r in zip(data[name],all_rows,strict=True)])==gold
    orig,revised,direct = map(hits,['compat','rewritten','direct'])
    reject = converted & ~safe
    guarded = np.where(safe,revised,orig)
    structural = np.where(converted,revised,direct)
    for name,s in [('fresh',slice(320)),('retention',slice(320,2240)),('probe',slice(2240,None))]:
        report['audit'][name] = dict(rejected=int(reject[s].sum()),
            blocked_fixes=int((reject & revised & ~orig)[s].sum()),
            prevented_errors=int((reject & ~revised & orig)[s].sum()),
            guarded_correct=int(guarded[s].sum()),structural_correct=int(structural[s].sum()))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    evaluate()
