"""Offline evaluation. Frozen Jev replies are never used as training targets."""
from experiments.ray144_eval import difference,score,softmax
from experiments.ray15_data import ROOT,OUT,read,sha256,np,json,ZipFile


def panels():
    rows,jev = [],[]
    for ver in (15,145,144,143,142,141):
        file = ROOT.parent/f'ray{ver}'/'external.json'
        folder = OUT if ver==15 else OUT.parent/f'ray-v14.{ver%10}'
        cache = read(folder/'jev.json')
        audit = read(folder/('external.json' if ver==15 else 'data.json'))
        assert cache['digest']==audit['digest']==sha256(file.read_bytes()).hexdigest()
        assert cache['model']=='jev-1.16.0'
        part = read(file)
        assert len(part)==len(cache['p'])==320
        rows.extend([(f'{ver}_{k}',d,q,opts,y) for k,d,q,opts,y in part])
        jev.extend(zip(cache['p'],cache['choice'],strict=True))
    with ZipFile(ROOT/'tokens.zip') as archive:
        raw = archive.read('meta.json')
        assert sha256(raw).hexdigest()==read(OUT/'data.json')['hashes']['meta.json']
        info = json.loads(raw)
    assert info['widths'][sum(info['splits'][:2]):]==[len(r[3]) for r in rows]
    return rows,jev


def acceptance(rows,z):
    accepted = [a[:len(r[3])]>0 for a,r in zip(z,rows,strict=True)]
    tp = sum(int(a[r[-1]]) for a,r in zip(accepted,rows))
    total = sum(len(a) for a in accepted)
    return dict(correct_accepted=tp,incorrect_accepted=int(sum(a.sum() for a in accepted))-tp,
                incorrect_total=total-len(rows),none=sum(int(not a.any()) for a in accepted),
                multiple=sum(int(a.sum()>1) for a in accepted))


def calibrated_score(rows,p,picks):
    stats,hits = score(rows,p,picks)
    confidence = np.array([a[j] for a,j in zip(p,picks)])
    bins = np.minimum((confidence*10).astype(int),9)
    stats['ece10'] = sum(abs((confidence-hits)[bins==i].sum()) for i in range(10))/len(rows)
    stats['nll'] = -np.mean([np.log(max(a[r[-1]],1e-15)) for a,r in zip(p,rows)])
    return stats,hits


def main():
    for k,v in read(OUT/'checksums.json').items():
        assert sha256((OUT/k).read_bytes()).hexdigest()==v
    rows,jev = panels()
    pred = read(OUT/'predictions.json')
    meta = read(OUT/'training.json')
    old = read(OUT.parent/'ray-v14.5/predictions.json')['nova145']['calibrated']
    logits = dict(nova145=np.array(pred['parent']+old))
    for mode in ('direct','compat'):
        for stage in ('initial','final'):
            key = mode if stage=='final' else mode+'_initial'
            logits[key] = np.asarray(pred[mode][stage])/meta[mode][stage+'_T']
    logits['mix'] = (logits['direct']+logits['compat'])/2
    assert all(len(z)==len(rows) and np.isfinite(z).all() for z in logits.values())
    report = {}
    for panel,s in [('fresh',slice(320)),('retention',slice(320,None))]:
        cases = rows[s]
        results,hits = {},{}
        for key,z in logits.items():
            p = [softmax(x[:len(r[3])]) for x,r in zip(z[s],cases,strict=True)]
            results[key],hits[key] = calibrated_score(cases,p,np.array([a.argmax() for a in p]))
        results['jev'],hits['jev'] = calibrated_score(cases,[np.array(p)/sum(p) for p,j in jev[s]],
                                           np.array([j for p,j in jev[s]]))
        for mode in ('direct','compat'):
            unscaled = [softmax(np.array(x[:len(r[3])])) for x,r in zip(pred[mode]['final'][s],cases)]
            results[mode]['uncalibrated'] = calibrated_score(cases,unscaled,np.array([a.argmax() for a in unscaled]))[0]
        for key,v in results.items():
            for field in ('wic_yes','mrpc_yes'):
                v.pop(field)
            print(panel,key,v['correct'],round(v['brier'],4),list(v['by_task'].values()))
        effects = {k+'-'+j:difference(hits[k],hits[j]) for k in ('compat','direct','mix')
                   for j in ('nova145','jev','direct','compat_initial','direct_initial') if k!=j}
        report[panel] = dict(models=results,effects=effects,
                             chance=np.mean([1/len(r[3]) for r in cases]),
                             majority_position=np.mean([np.bincount([r[-1] for r in cases[i:i+80]]).max()/80
                                                        for i in range(0,len(cases),80)]),
                             acceptance=acceptance(cases,logits['compat'][s]))
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
