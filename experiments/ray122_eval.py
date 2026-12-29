"""Local labels, matched item resampling and held-out temperature fitting."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray122_data import OUT, fresh, test_sets
from experiments.ray12_eval import PARENT, read, panels, stats, effect, compare, sigmoid
from experiments.ray11_analysis import calibration


def fit(z):
    y = np.tile([1,0,0,1],len(z)//4)
    temps = np.geomspace(.25,16,601)
    loss = [np.logaddexp(0,(1-2*y)*z/t).mean() for t in temps]
    return float(temps[np.argmin(loss)])


def metrics(z,temp):
    raw = stats(sigmoid(z))
    raw.pop('scores')
    raw['calibrated'] = calibration(sigmoid(z/temp),np.tile([1,0,0,1],160))
    raw['accuracy_by_template'] = ((z>0)==np.tile([1,0,0,1],160)).reshape(8,80).mean(1).tolist()
    return raw


def main():
    pairs,labels = test_sets()
    pairs['fresh'] = [p for _,g in fresh() for p in g]
    manifest = read(OUT/'data.json')
    for key,rows in pairs.items():
        assert sha256(json.dumps(rows).encode()).hexdigest()==manifest[key]['digest']
    scores = {'jev':dict(transfer=stats(read(PARENT/'transfer.json')['jev']['scores']))}
    scores['jev']['transfer'].pop('scores')
    for name in ('parent','ray','prism'):
        z = {k:np.asarray(v) for k,v in read(OUT/f'{name}.json').items()}
        assert all(v.shape==(manifest[k]['rows'],) and np.isfinite(v).all() for k,v in z.items())
        t = fit(z['cal'])
        scores[name] = dict(temperature=t,fresh=metrics(z['fresh'],t),transfer=metrics(z['transfer'],t),
                            panels=panels(z,labels))
        dev_t = fit(z['transfer'])
        scores[name]['posthoc'] = dict(dev_temperature=dev_t,
            fresh=calibration(sigmoid(z['fresh']/dev_t),np.tile([1,0,0,1],160)))
    for name,r in scores.items():
        r['effects'] = {}
        for ref,b in scores.items():
            if ref==name:
                continue
            entry = {}
            for key in ('transfer','fresh'):
                if key in b and key in r:
                    entry[key] = effect(np.subtract(r[key]['by_template'],b[key]['by_template']))
            if 'panels' in b and 'panels' in r:
                entry['macro'] = compare(b['panels'],r['panels'])['macro']
            r['effects'][ref] = entry
    for name,r in scores.items():
        r.get('panels',{}).pop('hits',None)
        print(name,[(k,round(r[k]['accuracy']*640),round(r[k]['complete']['delta']*160))
                    for k in ('transfer','fresh') if k in r],r.get('panels',{}).get('macro'))
    scores['fresh_order'] = list(dict.fromkeys(k for k,g in fresh()))
    (OUT/'summary.json').write_text(json.dumps(scores,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
