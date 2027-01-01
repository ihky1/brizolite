"""Public aggregate comparisons only. Separate from all student inputs."""
import json
from hashlib import sha256
import requests
from experiments.ray162_s1mb import SETS,ROOT,OUT,RESULTS

MODELS = ['typesafe__jev_1_13','typesafe__jev_1_14_preview','bespokelabs__Bespoke-Nimble-9B',
          'bespokelabs__Bespoke-Nimble-9B-v3','PelaAI__KnowLine-4B-Gen5','openjev__openjev_27b_bf16']


def main():
    path = ROOT/'view.json'
    if not path.exists():
        r = requests.get(f'https://huggingface.co/datasets/hotchpotch/s1mb-result/resolve/{RESULTS}/viewer-summary.json',timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)
    summary = json.loads(path.read_bytes())
    data = summary['payload']
    report = dict(revision=RESULTS,summary_source=summary['source'],sha256=sha256(path.read_bytes()).hexdigest(),models={})
    for i,model in enumerate(data['models']):
        if model['run_id'] not in MODELS:
            continue
        scores = {data['benchmarks'][r['benchmark']]['id']:r['metrics'].get('target_mass_at_prediction')
                  for r in data['results'] if r['model']==i and r['status']=='complete'}
        by_task = {k:scores.get(k+'-choice-test-v1') for k in SETS}
        if None in by_task.values():
            continue
        exposure = [r['benchmark_id'] for r in model['model'].get('training_exposure') or []
                    if r['benchmark_id'].split('-choice')[0] in SETS]
        report['models'][model['run_id']] = dict(name=model['model']['id'],by_task=by_task,
                mean=sum(by_task.values())/len(by_task),declared_exposure=exposure)
    spec = json.loads((OUT/'s1mb.json').read_text())
    assert report['models']['typesafe__jev_1_13']['by_task']=={k:spec['sets'][k]['published_jev_113'] for k in SETS}
    (OUT/'references.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
