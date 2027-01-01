"""Public Choice evaluation only. Never feed reference results to the student."""
import json
import lzma
from hashlib import sha256
import pyarrow.parquet as pq
from experiments.ray162_sources import ROOT,OUT

SETS = dict(arct='Apache-2.0',boardgameqa='CC-BY-4.0',corr2cause='MIT',lonli='MIT',
            miqa='CC-BY-4.0',**{'temporal-nli':'Apache-2.0'})
DATA = '10bcb8c6916b98b966cc1f03aab1781a7c354b4c'
RESULTS = 'f30d776d891811c555a5546fb96acc3d791a7826'


def rows():
    items = []
    for k in SETS:
        table = pq.read_table(ROOT/f's1-{k}.parquet')
        assert len(table)==100
        for row in table.to_pylist():
            x = row['input']
            dec, = x['decisions']
            target, = row['targets']
            assert dec['type']=='choice' and not dec['system_prompt'] and not dec['documents']
            assert target['annotation_kind']=='hard_label' and dec['id']==target['decision_id']
            opts = dec['criteria']
            ids = [a['id'] for a in opts]
            y = ids.index(target['ids'][target['probabilities'].index(1.)])
            items.append([k,x['state_json'],json.loads(dec['instructions_json']),
                          [json.loads(a['description_json']) for a in opts],y])
    return items


def prepare():
    import requests
    spec = dict(data=DATA,results=RESULTS,sets={})
    for key,license in SETS.items():
        name = key.replace('-','_')
        for repo,rev,file,suffix in [
            ('S1MB-english-v1',DATA,f'data/{name}/test/00000-of-00001.parquet','parquet'),
            ('s1mb-result',RESULTS,f'typesafe__jev_1_13/{key}-choice-test-v1.json.xz','xz')]:
            path = ROOT/f's1-{key}.{suffix}'
            if not path.exists():
                resp = requests.get(f'https://huggingface.co/datasets/hotchpotch/{repo}/resolve/{rev}/{file}',timeout=60)
                resp.raise_for_status()
                path.write_bytes(resp.content)
        data = ROOT/f's1-{key}.parquet'
        result = ROOT/f's1-{key}.xz'
        archive = json.loads(lzma.decompress(result.read_bytes()))
        assert archive['model']['id']=='jev-1.13.0'
        inputs = pq.read_table(data).to_pylist()
        assert {(r['case_id'],r['input']['decisions'][0]['id']) for r in inputs}=={
            (r['case_id'],r['question_id']) for r in archive['predictions']}
        spec['sets'][key] = dict(license=license,sha256=sha256(data.read_bytes()).hexdigest(),
            results_sha256=sha256(result.read_bytes()).hexdigest(),
            published_jev_113=archive['metrics']['target_mass_at_prediction'])
    (OUT/'s1mb.json').write_text(json.dumps(spec,indent=2))


if __name__=='__main__':
    prepare()
