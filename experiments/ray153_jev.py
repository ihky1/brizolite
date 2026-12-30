"""Private request cache, public probabilities only. No training access."""
import getpass
import requests
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from experiments.ray153_data import ROOT, OUT, read, json, sha256
import numpy as np


def payload(d,q,opts):
    return dict(model='jev-1.16.0',state={'context':d},
        questions={'answer':dict(type='choice',instructions=q,
            criteria={chr(97+i):s for i,s in enumerate(opts)})})


def main():
    audit = read(OUT/'external.json')
    assert sha256((ROOT/'external.json').read_bytes()).hexdigest()==audit['digest']
    rows = [payload(d,q,opts) for _,d,q,opts,_ in read(ROOT/'external.json')]
    path = ROOT/'jev.jsonl'
    done = {}
    if path.exists():
        for r in map(json.loads,path.read_text().splitlines()):
            assert r['request']==rows[r['i']]
            done[r['i']] = r
    if len(done)<len(rows):
        key = getpass.getpass('TypeSafe key (hidden): ')
    def request(i):
        start = perf_counter()
        resp = requests.post('https://api.typesafe.ai/v1/systemone',json=rows[i],
            headers={'Authorization':'Bearer '+key},timeout=35,allow_redirects=False)
        if resp.status_code!=200:
            raise RuntimeError(f'API status {resp.status_code}')
        r = resp.json()
        answer = r['answers']['answer']
        p = [answer['probabilities'][k] for k in rows[i]['questions']['answer']['criteria']]
        assert r['model']==rows[i]['model'] and all(0<=v<=1 for v in p)
        return dict(i=i,request=rows[i],p=p,choice=ord(answer['choice'])-97,
                    tokens=r['usage']['input_tokens'],seconds=perf_counter()-start)
    def call(i):
        import time
        for attempt in range(3):
            try:
                return request(i)
            except (requests.ConnectionError,requests.Timeout):
                if attempt==2:
                    raise
                time.sleep(2**attempt)
    with path.open('a') as f,ThreadPoolExecutor(4) as pool:
        for i in [*range(0,320,80),*range(0,320,4)]:
            assert sum(v['tokens'] for v in done.values())<500000
            for r in pool.map(call,[j for j in range(i,i+4) if j not in done]):
                print(json.dumps(r),file=f,flush=True)
                done[r['i']]=r
                if len(done)<=4:
                    print(r['p'],r['choice'])
    records = [done[i] for i in range(len(rows))]
    stats = dict(digest=audit['digest'],model=rows[0]['model'],tokens=sum(r['tokens'] for r in records),
                 network_ms=np.percentile([r['seconds']*1000 for r in records],[50,95]).tolist())
    print(stats)
    stats.update(p=[r['p'] for r in records],choice=[r['choice'] for r in records])
    (OUT/'jev.json').write_text(json.dumps(stats))


if __name__=='__main__':
    main()
