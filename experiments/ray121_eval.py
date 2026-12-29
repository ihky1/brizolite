"""Offline primary scoring. Missing generations never count as correct."""
import json
from hashlib import sha256
import numpy as np
from experiments.ray12_data import CKPT as PREV,test_sets
from experiments.ray121_data import CKPT
from experiments.ray_v121 import ARMS
from experiments.ray12_eval import PARENT,read,panels,stats,effect,compare,sigmoid
from experiments.ray12_direction import win


def generated(pred):
    assert len(pred)==640 and all(x in (0,1,None) for x in pred)
    y = np.tile([1,0,0,1],160)
    valid = np.array([x is not None for x in pred])
    ok = (np.array(pred,dtype=object)==y).reshape(-1,2,2)
    per = ok.all((1,2)).reshape(8,20).mean(1)
    return dict(n=len(pred),unparsed=int((~valid).sum()),accuracy=float(ok.mean()),
                parsed_accuracy=float(ok.sum()/valid.sum()) if valid.any() else None,
                complete=effect(per),by_template=per.tolist(),fact_pairs=int(ok.all(1).sum()),
                opposite_pairs=int(ok.all(2).sum()),yes=pred.count(1))


def main():
    pairs,labels = test_sets()
    out = {}
    manifest = read(CKPT/'data.json')
    old = read(PREV/'data.json')
    for k,rows in pairs.items():
        assert manifest[k]==old[k]
        assert sha256(json.dumps(rows).encode()).hexdigest()==old[k]['digest']
    prev = read(PARENT/'transfer.json')
    out['jev'] = dict(transfer=stats(prev['jev']['scores']))
    out['core'] = dict(transfer=stats(prev['complete']['scores']),panels=read(PARENT/'complete.json'))
    for mode in ('native','thinking'):
        raw = read(CKPT/f'{mode}.json')
        out[mode] = dict(transfer=generated(raw['predictions']),seconds=raw['seconds'],
                         mean_tokens=float(np.mean(raw['lengths'])),
                         at_cap=sum(v>=(256 if mode=='thinking' else 8) for v in raw['lengths']))
    for name in ('12-base','12-frozen','12-lora','12-partial',*ARMS):
        path = PREV if name.startswith('12-') else CKPT
        z = {k:np.array(v) for k,v in read(path/(name.removeprefix('12-')+'.json')).items()}
        assert z.keys()==pairs.keys()
        for k,r in z.items():
            assert np.isfinite(r).all() and len(r)==len(pairs[k])
        t = stats(sigmoid(z['transfer']))
        t['yes'] = int((z['transfer']>0).sum())
        a,b,c,d = z['transfer'].reshape(-1,4).T
        edges = np.stack([a-b,a-c,d-b,d-c])
        t['separable'] = int((edges>0).all(0).sum())
        t['direction'] = win(edges)
        out[name] = dict(transfer=t,panels=panels(z,labels))
    for k,r in out.items():
        t = r['transfer']
        t.pop('scores',None)
        r['effects'] = {}
        for ref in ('12-base','12-partial','12-lora','last','pair','multi','native','jev'):
            b = out[ref]
            delta = np.array(t['by_template'])-b['transfer']['by_template']
            entry = dict(complete=effect(delta))
            if 'panels' in b and 'panels' in r:
                entry['macro'] = compare(b['panels'],r['panels'])['macro']
            r['effects'][ref] = entry
        print(k,round(t['accuracy']*640),round(t['complete']['delta']*160),t.get('unparsed',0),
              t['fact_pairs'],t['opposite_pairs'],r.get('panels',{}).get('macro'))
    for r in out.values():
        r.get('panels',{}).pop('hits',None)
    (CKPT/'summary.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
