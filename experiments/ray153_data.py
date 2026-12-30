"""Fresh test sources. Short inputs to match the Nova decision window."""
from experiments.ray152_data import read,reorder,Random,json,sha256,Path,pq,Counter
from experiments.ray15_data import BASE,tokens
ROOT = Path('runs/ray153')
OUT = Path('checkpoints/ray-v15.3')
FILES = dict(subject='test.jsonl',tweet='irony/test-00000-of-00001.parquet',
             bbc='test.jsonl',hella='data/validation-00000-of-00001.parquet')


def convert(k,r):
    if k=='subject':
        return r['text'],'Is this sentence subjective?', ['No','Yes'],int(r['label_text']=='subjective')
    if k=='tweet':
        return r['text'],'Is this post ironic?', ['No','Yes'],r['label']
    if k=='bbc':
        labels = ['Technology','Business','Sport','Entertainment','Politics']
        text = ' '.join(r['text'].split())
        return text[:320].rsplit(' ',1)[0], 'Which topic best describes this article?',labels,r['label']
    return r['ctx'],'Which ending most plausibly continues the passage?',r['endings'],int(r['label'])


def freeze():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    rows,src = [],{}
    rng = Random(153)
    seen = {d.strip().casefold() for i in [152,15,145,144,143,142,141]
            for _,d,q,o,y in read(f'runs/ray{i}/external.json')}
    for k,file in FILES.items():
        info = read(ROOT/(k+'.json'))
        path = ROOT/(k+Path(file).suffix)
        src[k] = dict(repo=info['id'],revision=info['sha'],license=info.get('cardData',{}).get('license','unspecified'),
                      file=file,sha256=sha256(path.read_bytes()).hexdigest())
        pool = pq.read_table(path).to_pylist() if path.suffix=='.parquet' else list(map(json.loads,path.read_text().splitlines()))
        rng.shuffle(pool)
        counts = Counter()
        for r in pool:
            d,q,opts,y = convert(k,r)
            key = d.strip().casefold()
            if key in seen or not key or len(set(opts))!=len(opts) or any(not v.strip() for v in opts):
                continue
            if (k!='hella' and counts[y]>=80//len(opts)) or len(tokens(tok,[(d,q,opts)])[0])>235:
                continue
            seen.add(key)
            counts[y]+=1
            rows.append([k,*reorder(rng,d,q,opts,y)])
            if sum(counts.values())==80:
                break
        assert sum(counts.values())==80,(k,counts)
    raw = json.dumps(rows).encode()
    (ROOT/'external.json').write_bytes(raw)
    (OUT/'external.json').write_text(json.dumps(dict(digest=sha256(raw).hexdigest(),sources=src),indent=2))


if __name__=='__main__':
    freeze()
