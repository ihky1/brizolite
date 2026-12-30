"""Offline scorer. Bootstrap public cases within task blocks."""
from experiments.ray153_data import ROOT,OUT,read,sha256,json,Counter
from experiments.ray153_pack import test_rows
from experiments.ray15_eval import panels,calibrated_score,softmax,difference,np
from experiments.ray_v153 import ROUTES


def interventions(rows,z):
    y = np.array([r[-1] for r in rows])
    pred = np.array([np.argmax(a[:len(r[3])]) for r,a in zip(rows,z,strict=True)])
    hits = (pred==y).reshape(-1,2,2)
    p = pred.reshape(-1,2,2)
    return dict(correct=int(hits.sum()),both_wordings=int(hits.all(2).sum()),
        both_contexts=int(hits.all(1).sum()),all_four=int(hits.all((1,2)).sum()),
        rephrase_flips=int((p[:,:,0]!=p[:,:,1]).sum()),context_flips=int((p[:,0]!=p[:,1]).sum()),
        by_task={rows[i][0]:dict(correct=int(hits[i//4:i//4+20].sum()),
            all_four=int(hits[i//4:i//4+20].all((1,2)).sum())) for i in range(0,len(rows),80)})


def evaluate():
    for k,h in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==h
    cases = test_rows()
    assert sha256(json.dumps(cases).encode()).hexdigest()==read(OUT/'data.json')['test_sha256']
    rows,jev = [],[]
    for i,folder in [(153,OUT),(152,OUT.parent/'ray-v15.2')]:
        file = ROOT.parent/f'ray{i}'/'external.json'
        cache = read(folder/'jev.json')
        assert cache['model']=='jev-1.16.0'
        assert cache['digest']==read(folder/'external.json')['digest']==sha256(file.read_bytes()).hexdigest()
        rows.extend([(str(i)+'_'+k,d,q,o,y) for k,d,q,o,y in read(file)])
        jev.extend(zip(cache['p'],cache['choice'],strict=True))
    prior,oldjev = panels()
    rows.extend(prior)
    jev.extend(oldjev)
    assert len(jev)==len(rows)==2560
    data = read(OUT/'predictions.json')
    selected,proposed,allowed = [np.asarray(data.pop(k)) for k in ('selected','proposed','allowed')]
    assert np.all((selected!=2)|allowed) and np.all(allowed<=proposed)
    temp = read(OUT/'training.json')['temp']
    old = read(OUT.parent/'ray-v15/training.json')
    for k in ('direct','compat'):
        temp[k] = old[k]['final_T']
    temp['nova152'] = read(OUT.parent/'ray-v15.2/training.json')['temp']['routed']
    report = {}
    for panel,s in [('fresh',slice(320)),('retention',slice(320,2560)),
                    ('old_probe',slice(2560,2880)),('new_probe',slice(2880,None))]:
        panel_rows = cases[s]
        route_stats = dict(selected=Counter(ROUTES[i] for i in selected[s]),
            proposed=int(proposed[s].sum()),allowed=int(allowed[s].sum()),
            sequences=sum(1 if i==0 else len(row[3]) for i,row in zip(selected[s],panel_rows)),
            previous_sequences=sum(1+len(row[3])*(1+int(k)) for k,row in zip(proposed[s],panel_rows)))
        if 'probe' in panel:
            report[panel] = dict(routes=route_stats,models={k:interventions(panel_rows,z[s]) for k,z in data.items()})
            continue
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
        report[panel] = dict(models=results,effects=effects,routes=route_stats,
            chance=np.mean([1/len(r[3]) for r in rows[s]]),
            majority_position=np.mean([np.bincount([r[-1] for r in rows[s][i:i+80]]).max()/80
                                       for i in range(0,len(rows[s]),80)]))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    evaluate()
