"""Fresh and archived same-input comparisons, offline."""
from experiments.ray145_data import ROOT,OUT,PARENT,sha256,read,np,json,ZipFile
from experiments.ray144_eval import score,softmax,difference


def panel(cases,models,jev):
    stats,hits,picks = {},{},{}
    stats['jev'],hits['jev'] = score(cases,[np.array(p)/sum(p) for p,j in jev],np.array([j for p,j in jev]))
    for k,z in models.items():
        p = [softmax(np.asarray(x[:len(row[3])])) for x,row in zip(z,cases,strict=True)]
        picks[k] = np.array([a.argmax() for a in p])
        stats[k],hits[k] = score(cases,p,picks[k])
    for name in ('raw','calibrated','nova144','qwen'):
        prefix = {'raw':'','calibrated':'cal_'}.get(name,name+'_')
        a,b = prefix+'one',prefix+'reverse'
        stats[name].update(both=int((hits[a]*hits[b]).sum()),flips=int((picks[a]!=picks[b]).sum()))
    for name in hits:
        for t in ('wic','mrpc'):
            ids = [i for i,r in enumerate(cases) if r[0]==t]
            if ids:
                stats[name][t+'_bias_pp'] = 100*(stats[name][t+'_yes']/len(ids)-.5)
    stats['effects'] = {k:difference(hits['calibrated'],v) for k,v in hits.items() if k!='calibrated'}
    stats['training_effect'] = difference(hits['raw'],hits['nova144'])
    return stats,hits


def main():
    for path in (OUT,PARENT):
        for k,v in read(path/'checksums.json').items():
            assert sha256((path/k).read_bytes()).hexdigest()==v
    pred = read(OUT/'predictions.json')
    old = read(PARENT/'predictions.json')
    cases,jev = [],[]
    for ver in (145,144,143,142,141):
        f = ROOT.parent/f'ray{ver}'/'external.json'
        folder = OUT.parent/f'ray-v14.{ver%10}'
        cache = read(folder/'jev.json')
        assert cache['digest']==read(folder/'data.json')['digest']==sha256(f.read_bytes()).hexdigest()
        assert cache['model']=='jev-1.16.0'
        cases.extend(read(f))
        jev.extend(zip(cache['p'],cache['choice'],strict=True))
    with ZipFile(ROOT/'tokens.zip') as z,ZipFile(ROOT.parent/'ray144/tokens.zip') as prev:
        assert json.loads(z.read('meta.json'))['widths']==[len(r[3]) for r in cases]
        x = np.frombuffer(z.read('eval.bin'),'<i4').reshape(-1,4,320)
        assert x[320:,:2].tobytes()==prev.read('eval.bin')
    models = pred['nova145']
    for name in ('qwen','nova144'):
        for suffix,key in [('','raw'),('_one','one'),('_reverse','reverse')]:
            models[name+suffix] = pred[name][key]+old[name+suffix]
    result = {}
    archived = []
    for key,s in [('fresh',slice(320)),('prior',slice(320,640)),('history',slice(640,None))]:
        arms = {k:v[s] for k,v in models.items()}
        if key=='fresh':
            for name in ('qwen','nova144'):
                arms[name+'_blank'] = pred[name]['calibrated']
        result[key],hits = panel(cases[s],arms,jev[s])
        if key!='fresh':
            archived.append(hits)
    h = {k:np.concatenate([a[k] for a in archived]) for k in archived[0]}
    result['retention'] = {k:dict(n=len(v),correct=int(v.sum()),accuracy=v.mean()) for k,v in h.items()}
    result['retention']['effects'] = {k:difference(h['calibrated'],v) for k,v in h.items() if k!='calibrated'}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k in ('qwen','nova144','raw','calibrated','one','cal_one','jev','nova144_blank'):
        r = result['fresh'][k]
        print(k,r['correct'],list(r['by_task'].values()),r['wic_yes'],r['mrpc_yes'],r.get('flips'),round(r['brier'],4),result['retention'].get(k))
    print({k:result['fresh']['effects'][k] for k in ('nova144','qwen','one','raw','jev')})


if __name__=='__main__':
    main()
