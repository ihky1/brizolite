"""Rebuild local inputs from pinned files. The base weights are downloaded on Modal."""
from experiments.ray17_data import ROOT,OUT,read,sha256,EXTRA,DATA,source
from experiments.ray_v16 import verify
import requests,json


def fetch(url,path):
    if not path.exists():
        r = requests.get(url,timeout=90)
        r.raise_for_status()
        path.write_bytes(r.content)


def main():
    (ROOT/'base').mkdir(parents=True,exist_ok=True)
    spec = read(OUT/'data.json')
    for key,m in read(OUT/'models.json').items():
        repo,rev = m['repo'],m['revision']
        fetch(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true',ROOT/(key+'.json'))
        if key=='base':
            for name in ['chat_template.jinja','tokenizer.json']:
                dest = ROOT/'base'/name
                fetch(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',dest)
                verify(dest,m['files'][name])
    for key,digest in spec['sets'].items():
        file = key if key in EXTRA else key.replace('-','_')
        fetch(f'https://huggingface.co/datasets/hotchpotch/S1MB-english-v1/resolve/{DATA}/data/{file}/test/00000-of-00001.parquet',source(key))
        verify(source(key),digest)
    for key,m in [('stsb',spec['stsb'])]+[(k,v) for k,v in read(OUT.parent/'ray-v16.2/external.json')['sources'].items()
                                           if k in ('science','grammar','duplicates')]:
        folder = ROOT if key=='stsb' else ROOT.parent/'ray162'
        dest = folder/(key+'.parquet')
        fetch(f"https://huggingface.co/datasets/{m['repo']}/resolve/{m['revision']}/{m['file']}",dest)
        verify(dest,m['sha256'])
        if key=='stsb':
            (ROOT/'stsb.json').write_text(json.dumps({k:v for k,v in m.items() if k!='sha256'}))


if __name__=='__main__':
    main()
