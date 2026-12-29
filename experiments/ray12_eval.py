"""Offline evaluation using fixed ordering and previously measured Jev scores."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.ray12_data import CKPT,test_sets
from experiments.ray_v12 import ARMS
from experiments.ray111_eval import stats
from experiments.ray11_analysis import effect
from experiments.ray10_eval import compare,ndcg

PARENT = Path('checkpoints/ray-v11.1')


def read(path):
    return json.loads(path.read_text())


def groups(values,labels):
    sizes = list(map(len,labels))
    assert len(values)==sum(sizes)
    return np.split(values,np.cumsum(sizes)[:-1])


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-80,80)))


def panels(z,labels):
    gold,counts = labels['scifact']
    choices = labels['alchemy']
    hits = dict(rte=z['rte']>=0,copa=z['copa'].reshape(-1,2).argmax(1),boolq=z['boolq']>=0)
    hits = {k:(v==labels[k]).tolist() for k,v in hits.items()}
    hits['scifact'] = [float(ndcg([g[i] for i in np.argsort(-s,kind='stable')],n))
                       for s,g,n in zip(groups(z['scifact'],gold),gold,counts,strict=True)]
    hits['alchemy'] = [bool(g[s.argmax()]) for s,g in zip(groups(z['alchemy'],choices),choices,strict=True)]
    scores = {k:float(np.mean(v)) for k,v in hits.items()}
    return dict(hits=hits,scores=scores,macro=float(np.mean(list(scores.values()))),
                unhandled=sum(not any(g) for g in choices),
                brier=float(np.mean((sigmoid(z['boolq'])-labels['boolq'])**2)))


def main():
    pairs,labels = test_sets()
    manifest = read(CKPT/'data.json')
    for key,rows in pairs.items():
        assert sha256(json.dumps(rows).encode()).hexdigest()==manifest[key]['digest']
    assert manifest['transfer']['digest']==read(Path('checkpoints/ray-v11/holdout.json'))['sha256']
    prev = read(PARENT/'transfer.json')
    old = read(PARENT/'complete.json')
    out = {'core11.1':dict(transfer=stats(prev['complete']['scores']),panels=old),
           'jev1.16':dict(transfer=stats(prev['jev']['scores']))}
    for arm in ARMS:
        z = {k:np.asarray(v) for k,v in read(CKPT/f'{arm}.json').items()}
        assert set(z)==set(pairs)
        for k,values in z.items():
            assert values.shape==(len(pairs[k]),) and np.isfinite(values).all()
        out[arm] = dict(transfer=stats(sigmoid(z['transfer'])),panels=panels(z,labels))
    for arm,d in out.items():
        t = d['transfer']
        d['paired_effects'] = {k:effect(np.array(t['by_template'])-v['transfer']['by_template'])
                               for k,v in out.items() if k!=arm}
        if 'panels' in d:
            d['five_panel_effects'] = {k:compare(v['panels'],d['panels']) for k,v in out.items()
                                       if k!=arm and 'panels' in v}
        print(arm,round(640*t['accuracy']),round(160*t['complete']['delta']),
              t['fact_pairs'],t['opposite_pairs'],round(t['brier'],4),d.get('panels',{}).get('macro'))
    for d in out.values():
        d.get('panels',{}).pop('hits',None)
        d['transfer'].pop('scores')
    (CKPT/'summary.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
