"""Rebuild private Core-10 results without contacting Jev."""
import json
from pathlib import Path
import sys
import torch
from experiments.ray_v10 import Universal

FILES = dict(short='20261030T150120Z.json',long='20261030T153336Z-long.json',
             context='20261103T221421Z-context-fanout.json')
ROOT = Path.home()/'code/yesman/eval'


def read(probe):
    for group,name in FILES.items():
        labels = {r['id']:r['nonsense'] for r in probe.load_set(group)}
        for row in json.loads((ROOT/'results'/name).read_text()):
            state = row.get('state') or {'question':row['question']}
            assert row['response']['model']=='jev-1.14.0'
            a = row['response']['answers']
            yield dict(set=group,file=name,id=row['id'],lang=row['lang'],q=state['question'],
                       d=state.get('situation',''),bad=labels[row['id']],jev=a['verdict']['noul'],
                       kind=a['kind']['choice'],fits=a.get('fits',{}).get('noul')),a


def main():
    sys.path.insert(0,str(ROOT))
    import probe
    torch.set_num_threads(4)
    model = Universal().load()
    rows,answers = zip(*read(probe))
    def probabilities(pairs):
        return torch.tensor(model.score(pairs),dtype=torch.float64).sigmoid().tolist()
    for r,p in zip(rows,probabilities([(r['d'],r['q']) for r in rows]),strict=True):
        r.update(ray=p,cut=len(model.tok.encode(r['d'],add_special_tokens=False))>72)
    ctx = [(r,a) for r,a in zip(rows,answers) if r['set']=='context']
    docs = [r['q']+' '+r['d'] for r,a in ctx]
    valid = probabilities([(d,probe.FITS_QUESTION['instructions']) for d in docs])
    kinds = list(probe.KIND_CRITERIA)
    scores = model.score([(d,'Does the text imply this? '+v) for d in docs for v in probe.KIND_CRITERIA.values()])
    bars = []
    for i,(r,a) in enumerate(ctx):
        rank = scores[i*len(kinds):(i+1)*len(kinds)]
        r.update(valid=valid[i],category=kinds[rank.index(max(rank))],bars={})
        for name,c in probe.TOPICS[r['kind']]:
            field = r['kind']+'_'+name
            r['bars'][field] = [a[field]['noul']]
            bars.append((docs[i],c))
    values = iter(probabilities(bars))
    for r,a in ctx:
        for v in r['bars'].values():
            v.append(next(values))
    dest = Path('runs/yesman/rows.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('x') as f:
        json.dump(rows,f,ensure_ascii=False)


if __name__=='__main__':
    main()
