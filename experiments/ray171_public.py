"""Audit all matched public tasks, separated by the teacher's own disclosure."""
from experiments.ray171_data import OUT, PRIOR, read, sha256, json, Path, np


def audit():
    path = Path('runs/ray162/view.json')
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest==read(PRIOR.parent/'ray-v16.2/references.json')['sha256']
    data = read(path)['payload']
    def tasks(name):
        out = {}
        exposed = set()
        for i,m in enumerate(data['models']):
            if m['run_id']!=name:
                continue
            exposed.update(x['benchmark_id'] for x in m['model'].get('training_exposure') or [])
            for r in data['results']:
                if r['model']!=i or r['status']!='complete':
                    continue
                b = data['benchmarks'][r['benchmark']]
                assert b['id'] not in out
                out[b['id']] = (b['task'],r['metrics'][b['primary_metric']])
        return out,exposed
    know,exposed = tasks('PelaAI__KnowLine-4B-Gen5')
    jev,_ = tasks('typesafe__jev_1_13')
    matched = sorted(know.keys() & jev.keys())
    result = dict(sha256=digest,matched=len(matched),groups={})
    for name in ('all','declared','undeclared'):
        groups = {}
        for task in ('choice','noul','score','box'):
            keys = [k for k in matched if know[k][0]==task and
                    (name=='all' or (name=='declared')==(k in exposed))]
            if not keys:
                continue
            a,b = np.array([[know[k][1],jev[k][1]] for k in keys]).T
            diff = (a-b)*(1 if task in ('choice','box') else -1)
            groups[task] = dict(count=len(keys),know=a.mean(),jev=b.mean(),
                wins=int(sum(diff>0)),ties=int(sum(diff==0)),
                lead=diff.mean(),leave_one_out=np.percentile((diff.sum()-diff)/(len(diff)-1),[0,100]).tolist(),
                tasks={k:[know[k][1],jev[k][1]] for k in keys})
        result['groups'][name] = groups
    return result


if __name__=='__main__':
    (OUT/'public.json').write_text(json.dumps(audit(),indent=2))
