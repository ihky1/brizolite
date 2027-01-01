"""Resolve pinned teacher assets. Only the audited small-choice prompt builder runs locally."""
from pathlib import Path
import json
from hashlib import sha256,sha1
import requests

ROOT = Path('runs/ray162')
OUT = Path('checkpoints/ray-v16.2')
REPOS = {'q35':('Qwen/Qwen3.5-9B','c202236235762e1c871ad0ccb60c8ee5ba337b9a'),
         'nimble':('bespokelabs/Bespoke-Nimble-9B','bd792f44ec8e265be861bfcdf4e05967ffe0e858')}


def prepare():
    spec = {}
    for key,(repo,rev) in REPOS.items():
        path = ROOT/key
        path.mkdir(exist_ok=True,parents=True)
        r = requests.get(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',timeout=40)
        r.raise_for_status()
        m = r.json()
        assert m['sha']==rev and m['cardData']['license']=='apache-2.0'
        files = {}
        for f in m['siblings']:
            name = f['rfilename']
            if name not in ('adapter_config.json','config.json','model.safetensors.index.json','tokenizer.json',
                             'tokenizer_config.json','chat_template.jinja','parallel_schema.py') and not name.endswith('.safetensors'):
                continue
            h = f.get('lfs',{}).get('sha256',f['blobId'])
            files[name] = h
            if name.endswith('.safetensors'):
                continue
            r = requests.get(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',timeout=60)
            r.raise_for_status()
            raw = r.content
            assert (sha256(raw) if len(h)==64 else sha1(f'blob {len(raw)}\0'.encode()+raw)).hexdigest()==h
            (path/name).write_bytes(raw)
        spec[key] = dict(repo=repo,revision=rev,files=files,license='apache-2.0')
    (OUT/'teachers.json').write_text(json.dumps(spec,indent=2))


def datasets():
    """Restore the public splits by the exact revisions used for this study."""
    sources = json.loads((OUT/'external.json').read_text())['sources']
    for key,spec in sources.items():
        path = ROOT/(key+'.parquet')
        if not path.exists():
            url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['file']}"
            resp = requests.get(url,timeout=90)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        assert sha256(path.read_bytes()).hexdigest()==spec['sha256']
        meta = {k:v for k,v in spec.items() if k!='sha256'}
        (ROOT/(key+'.source.json')).write_text(json.dumps(meta))


if __name__=='__main__':
    prepare()
    datasets()
