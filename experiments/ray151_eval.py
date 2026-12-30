"""Offline scoring, paired uncertainty, interventions and retention."""
from experiments.ray15_eval import panels,calibrated_score,softmax,difference,read,np
from experiments.ray151_data import OUT,ROOT,probe,sha256,json
from experiments.ray151_transfer import build


def paired_probe(cases,z):
    y = np.array([r[-1] for r in cases])
    picks = np.asarray(z)[:,:2].argmax(1)
    hits = (picks==y).reshape(-1,2,2)
    choices = picks.reshape(-1,2,2)
    return dict(correct=int(hits.sum()),both_wordings=int(hits.all(2).sum()),
                both_directions=int(hits.all(1).sum()),all_four=int(hits.all((1,2)).sum()),
                prompt_flips=int((choices[:,:,0]!=choices[:,:,1]).sum()),
                context_flips=int((choices[:,0]!=choices[:,1]).sum()),
                by_task={cases[i][0]:dict(correct=int(hits[i//4:i//4+20].sum()),
                    all_four=int(hits[i//4:i//4+20].all((1,2)).sum())) for i in range(0,len(y),80)})


def transfer():
    data = read(OUT/'transfer.json')
    cases = build()
    assert data.pop('digest')==sha256(json.dumps(cases).encode()).hexdigest()
    stats = {}
    acc = {}
    for k,item in data.items():
        p = np.array([np.argmax(v) for v in item['p']])
        h = (p==np.array([r[-1] for r in cases])).reshape(-1,2)
        stats[k] = dict(correct=int(h.sum()),both=int(h.all(1).sum()),
            flips=int((p[::2]!=p[1::2]).sum()),by_task=item['tasks'])
        acc[k] = h.mean(1)
    for k,v in acc.items():
        d = (acc['hyp']-v)*100
        rng = np.random.default_rng(17)
        draws = np.mean([rng.choice(a,(5000,120)).mean(1) for a in d.reshape(2,120)],axis=0)
        stats[k]['hyp_minus_model_pp'] = d.mean()
        stats[k]['ci95'] = np.percentile(draws,[2.5,97.5]).tolist()
    return stats


def main():
    for k,digest in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==digest
    rows,jev = panels()
    cases = list(probe())
    assert read(OUT/'data.json')['probe']==sha256(json.dumps(cases).encode()).hexdigest()
    parent = OUT.parent/'ray-v15'
    pred = read(OUT/'predictions.json')
    base = read(parent/'predictions.json')
    old = read(parent/'training.json')
    new = read(OUT/'training.json')['compat']
    z = {m:np.asarray(base[m]['final'])/old[m]['final_T'] for m in ['direct','compat']}
    for stage,name in [('initial','adapter'),('final','hyp')]:
        z[name] = np.asarray(pred['hyp'][stage][:len(rows)])/new[stage+'_T']
    z['raw'] = z['hyp']*new['final_T']
    report = {}
    for label,s in [('all',slice(None)),('latest',slice(320)),('earlier',slice(320,None))]:
        results,hits = {},{}
        for key in [*z,'jev']:
            if key=='jev':
                p = [np.array(a)/sum(a) for a,j in jev[s]]
                picks = np.array([j for a,j in jev[s]])
            else:
                p = [softmax(x[:len(r[3])]) for x,r in zip(z[key][s],rows[s],strict=True)]
                picks = np.array([a.argmax() for a in p])
            v,hits[key] = calibrated_score(rows[s],p,picks)
            results[key] = {k:a for k,a in v.items() if not k.endswith('_yes')}
        effects = {k:difference(hits['hyp'],h) for k,h in hits.items() if k not in ('hyp','raw')}
        report[label] = dict(models=results,hyp_minus=effects)
        print(label,{k:v['correct'] for k,v in results.items()})
    report['probe'] = {m:paired_probe(cases,pred[m]) for m in ('direct','compat')}
    report['probe']['hyp'] = paired_probe(cases,pred['hyp']['final'][len(rows):])
    report['probe']['adapter'] = paired_probe(cases,pred['hyp']['initial'][len(rows):])
    report['transfer'] = transfer()
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
