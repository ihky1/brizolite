"""One independently issued request per synthetic judgment. No private inputs."""
import getpass
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import requests
from experiments.ray11_holdout import held

ROOT = Path('runs/ray111')


def payload(d,q):
    return dict(model='jev-1.16.0',state={'context':d},
                questions={'answer':dict(type='noul',instructions=q)})


def main():
    key = getpass.getpass('TypeSafe key (hidden): ')
    rows = [payload(d,q) for _,group in held() for d,q in group]
    assert len(rows)==640
    path = ROOT/'jev.jsonl'
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            item = json.loads(line)
            assert item['request']==rows[item['i']]
            done[item['i']] = item
    def call(i):
        start = perf_counter()
        resp = requests.post('https://api.typesafe.ai/v1/systemone',json=rows[i],
            headers={'Authorization':'Bearer '+key},timeout=35,allow_redirects=False)
        if resp.status_code!=200:
            raise RuntimeError(f'API status {resp.status_code}')
        r = resp.json()
        p = r['answers']['answer']['noul']
        assert r['model']==rows[i]['model'] and 0<=p<=1
        return dict(i=i,request=rows[i],p=p,tokens=r['usage']['input_tokens'],seconds=perf_counter()-start)
    with path.open('a') as f,ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),4):
            assert sum(v['tokens'] for v in done.values())<1000000
            for r in pool.map(call,[j for j in range(i,i+4) if j not in done]):
                print(json.dumps(r),file=f,flush=True)
                done[r['i']]=r
            if i%80==0:
                print(len(done),sum(v['tokens'] for v in done.values()),flush=True)
    print(len(done),sum(v['tokens'] for v in done.values()))


if __name__=='__main__':
    main()
