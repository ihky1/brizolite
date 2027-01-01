"""Small-model shortlists from complete published English S1MB task subsets."""
import json
from hashlib import sha256
from pathlib import Path
from experiments.ray17_data import OUT,ROOT,TASKS,read


def rank():
    path = ROOT.parent/'ray162/view.json'
    assert sha256(path.read_bytes()).hexdigest()==read(OUT.parent/'ray-v16.2/references.json')['sha256']
    data = read(path)['payload']
    keys = [k.replace('_','-')+'-'+('choice' if j<6 else 'noul' if j<8 else 'score')+'-test-v1'
            for j,k in enumerate(TASKS)]
    results = {}
    for r in data['results']:
        b = data['benchmarks'][r['benchmark']]
        if b['id'] in keys and r['status']=='complete' and r['scoring']['eligible']:
            results.setdefault(r['model'],{})[b['id']] = r['metrics'][b['primary_metric']]
    rows = []
    for i,metrics in results.items():
        m = data['models'][i]['model']
        count = m.get('total_params')
        if not count or count>5_000_000_000 or len(metrics)!=len(keys):
            continue
        v = [metrics[k] for k in keys]
        rows.append(dict(name=m['id'],parameters=count,choice=sum(v[:6])/6,noul=sum(v[6:8])/2,
                        score=sum(v[8:])/2,declared=[x['benchmark_id'] for x in m.get('training_exposure') or []
                        if x['benchmark_id'] in keys]))
    rows.sort(key=lambda r:-r['choice'])
    (OUT/'shortlist.json').write_text(json.dumps(rows,indent=2))
    for k in ('choice','noul','score'):
        print(k,[(r['name'],round(r[k],4)) for r in sorted(rows,key=lambda a:a[k],reverse=k=='choice')[:4]])
    print(len(rows),[(r['name'],round(r['choice'],3)) for r in rows if r['parameters']<=2_500_000_000][:4])


if __name__=='__main__':
    rank()
