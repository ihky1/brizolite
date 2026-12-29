"""Offline evaluation on held-out truth tables, prior prompts and panels."""
from hashlib import sha256
import json
from itertools import permutations
import numpy as np
from experiments.ray123_data import OUT, worlds, rules, BITS
from experiments.ray122_data import fresh, test_sets
from experiments.ray12_eval import PARENT, read, panels, stats, effect, compare, sigmoid
from experiments.ray11_analysis import calibration


def causal(z,gold):
    p = sigmoid(z.reshape(-1,5))
    correct = (p>.5)==gold
    changed = gold[:,1:]!=gold[:,:1]
    stable = ~changed
    same = (p[:,1:]>.5)==(p[:,:1]>.5)
    per = correct.all(1).reshape(12,-1).mean(1)
    return dict(**calibration(p.flatten(),gold.flatten()),complete=effect(per),by_rule=per.tolist(),
                changed_n=int(changed.sum()),changed=float(correct[:,1:][changed].mean()),
                stable=float(correct[:,1:][stable].mean()),irrelevant_agreement=float(same[:,-1].mean()),
                transition_accuracy=float((same==stable).mean()),initial=float(correct[:,0].mean()),
                future=float(correct[:,1:].mean()),pairs=int((correct[:,:1]&correct[:,1:]).sum()))


def main():
    pairs,labels = test_sets()
    pairs['fresh'] = [p for _,g in fresh() for p in g]
    groups = list(worlds(56,68,4,91))
    gold = np.array([y for _,y in groups])
    pairs['causal'] = [p for g,_ in groups for p in g]
    m = read(OUT/'data.json')
    for key,rows in pairs.items():
        assert sha256(json.dumps(rows).encode()).hexdigest()==m[key]['digest']
    scores = {'jev':dict(transfer=stats(read(PARENT/'transfer.json')['jev']['scores']))}
    for arm in ('parent','ray122','prism122','control','disabled','joint'):
        z = {k:np.asarray(v) for k,v in read(OUT/f'{arm}.json').items()}
        assert all(z[k].shape==(len(rows),) and np.isfinite(z[k]).all() for k,rows in pairs.items())
        scores[arm] = dict(causal=causal(z['causal'],gold),panels=panels(z,labels),
                           transfer=stats(sigmoid(z['transfer'])),fresh=stats(sigmoid(z['fresh'])))
    diag = read(OUT/'forecast.json')
    pred = np.array(diag.pop('forecast'))
    start = z['causal'][::5,None]
    for arm,v in [('simulation',pred),('swapped',np.roll(pred,1,1)),('copy',np.tile(start,(1,4)))]:
        scores[arm] = dict(causal=causal(np.column_stack([start,v]),gold))
    for arm,r in scores.items():
        r['effects'] = {}
        for ref,b in scores.items():
            if ref==arm:
                continue
            entry = {}
            for key,field in [('transfer','by_template'),('fresh','by_template'),('causal','by_rule')]:
                if key in b and key in r:
                    entry[key] = effect(np.subtract(r[key][field],b[key][field]))
            if 'panels' in b and 'panels' in r:
                entry['macro'] = compare(b['panels'],r['panels'])['macro']
            r['effects'][ref] = entry
    for name,r in scores.items():
        r.get('panels',{}).pop('hits',None)
        for k in ('transfer','fresh'):
            r.get(k,{}).pop('scores',None)
        print(name,[(k,round(r[k]['accuracy']*n),round(r[k]['complete']['delta']*g))
                    for k,n,g in [('transfer',640,160),('fresh',640,160),('causal',1920,384)] if k in r],
              r.get('panels',{}).get('macro'))
    tables = rules()
    equivalent = {tuple(t[BITS.index(tuple(v[i] for i in perm))] for v in BITS)
                  for t,_ in tables[:56] for perm in permutations(range(3))}
    unseen = [i for i,(t,_) in enumerate(tables[56:68]) if t not in equivalent]
    scores['posthoc'] = dict(unseen_indices=unseen,groups=32*len(unseen),
        complete={k:round(sum(r['causal']['by_rule'][i] for i in unseen)*32)
                  for k,r in scores.items() if 'causal' in r})
    scores['latent_mse'] = diag
    (OUT/'summary.json').write_text(json.dumps(scores,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
