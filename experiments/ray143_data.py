"""Frozen new tasks, class-balanced replay and verified teacher cache."""
from experiments.ray142_data import (Path,BASE,read,sha256,Random,json,np,ZipFile,
    ZIP_DEFLATED,Counter,matrix,reorder,LIMIT)

ROOT = Path('runs/ray143')
OUT = Path('checkpoints/ray-v14.3')
LAST = OUT.parent/'ray-v14.2'
SOURCES = {
    'winogrande': ('allenai/winogrande','01e74176c63542e6b0bcb004dcdea22d94fb67b5','unspecified','winogrande_xl'),
    'wic': ('aps/super_glue','3de24cf8022e94f4ee4b9d55a6f539891524d646','other','wic'),
    'mrpc': ('nyu-mll/glue','bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c','other','mrpc'),
    'openbook': ('allenai/openbookqa','388097ea7776314e93a529163e0fea805b8a6454','unknown','main')}


def convert(k,r):
    if k=='winogrande':
        return r['sentence'],'Which option fits the blank marked _?',[r['option1'],r['option2']],int(r['answer'])-1
    if k=='openbook':
        return r['question_stem'],'Which answer is correct?',r['choices']['text'],r['choices']['label'].index(r['answerKey'])
    d = r['sentence1']+'\n'+r['sentence2']
    if k=='wic':
        return d,f'Does the word "{r["word"]}" have the same meaning in both sentences?',['No','Yes'],r['label']
    return d,'Are these two statements paraphrases of one another?',['No','Yes'],r['label']


def freeze(tok):
    import pyarrow.parquet as pq
    rng = Random(143)
    cases = []
    skipped = Counter()
    for k in SOURCES:
        items = pq.read_table(ROOT/(k+'.parquet')).to_pylist()
        rng.shuffle(items)
        seen = set()
        count = Counter()
        for r in items:
            row = reorder(rng,*convert(k,r))
            d,q,opts,y = row
            if (k in ('mrpc','wic') and count[opts[y]]>=40):
                continue
            if (d in seen or len(set(s.strip().lower() for s in opts))!=len(opts)
                    or any(not s.strip() for s in opts) or (matrix(tok,[row],True)[:,-1]>=0).any()):
                skipped[k]+=1
                continue
            seen.add(d)
            count[opts[y]]+=1
            cases.append([k,*row])
            if len(seen)==80:
                break
        assert len(seen)==80
    (ROOT/'external.json').write_text(json.dumps(cases))
    return cases,dict(skipped=skipped,sources={k:[*v,sha256((ROOT/(k+'.parquet')).read_bytes()).hexdigest()]
        for k,v in SOURCES.items()},digest=sha256((ROOT/'external.json').read_bytes()).hexdigest())


def sample(rows,widths,ys,rng):
    # Equal width strata. Cycle over semantic gold labels within recurring tasks.
    from collections import defaultdict,deque
    selected = []
    for w in (2,3,4,5):
        ids = [i for i,v in enumerate(widths) if v==w]
        rng.shuffle(ids)
        buckets = defaultdict(deque)
        for i in ids:
            d,q,opts = rows[i]
            recurring = q.startswith(('Which emotion','Which customer','Relation to this hypothesis')) or sorted(opts)==['No','Yes']
            key = opts[ys[i]] if recurring else 'free:'+str(i)
            buckets[key].append(i)
        common = [b for b in buckets.values() if len(b)>1]
        free = [b[0] for b in buckets.values() if len(b)==1]
        quota = min(192,sum(map(len,common)))
        subset = []
        while len(subset)<quota:
            for b in common:
                if b and len(subset)<quota:
                    subset.append(b.popleft())
        rest = free+[i for b in common for i in b]
        subset.extend(rng.sample(rest,384-len(subset)))
        selected.extend(subset)
    rng.shuffle(selected)
    return selected


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    cases,audit = freeze(tok)
    rng = Random(17)
    with ZipFile('runs/ray142/tokens.zip') as z:
        def get(name):
            raw = z.read(name)
            assert sha256(raw).hexdigest()==read(LAST/'data.json')['hashes'][name]
            return raw
        meta = json.loads(get('meta.json'))
        rows = json.loads(get('teach.json'))
        w,y = meta['train_width'],meta['gold']
        ids = sample(rows,w,y,rng)
        offsets = np.cumsum([0]+w)
        tr = np.frombuffer(get('train.bin'),'<i4').reshape(-1,LIMIT)
        files = {'train.bin':np.concatenate([tr[offsets[i]:offsets[i+1]] for i in ids]).tobytes()}
        for name,joint in [('test',False),('visible',True)]:
            files[name+'.bin'] = matrix(tok,[r[1:] for r in cases],joint).tobytes()+get(name+'.bin')
    assert sha256((LAST/'teacher.json').read_bytes()).hexdigest()==read(LAST/'checksums.json')['teacher.json']
    p = read(LAST/'teacher.json')['probabilities']
    assert all(len(p[i])==w[i] and abs(sum(p[i])-1)<1e-5 for i in ids)
    with ZipFile('runs/ray14/tokens.zip') as z:
        raw = z.read('1.bin')
        labels = z.read('1.y')
        lock = read(OUT.parent/'ray-v14/data.json')['manifest']['1']
        assert sha256(raw).hexdigest()==lock['tokens_sha256'] and sha256(labels).hexdigest()==lock['labels_sha256']
        replay = [i for start in range(0,3072,768) for c in (0,1)
                  for i in rng.sample([j for j in range(start,start+768) if labels[j]==c],160)]
        rng.shuffle(replay)
        files['replay.bin'] = np.frombuffer(raw,'<i4').reshape(-1,LIMIT)[replay].tobytes()
    def unique(k):
        return {r.tobytes() for r in np.frombuffer(files[k+'.bin'],'<i4').reshape(-1,LIMIT)}
    assert not (unique('train')|unique('replay')) & (unique('test')|unique('visible'))
    info = dict(train_width=[w[i] for i in ids],gold=[y[i] for i in ids],soft=[p[i] for i in ids],
                binary=[labels[i] for i in replay],test_width=[len(r[3]) for r in cases]+meta['test_width'])
    # Inverse square-root frequency only for recurring semantic classes.
    def label(i):
        d,q,opts = rows[i]
        if q.startswith(('Which emotion','Which customer','Relation to this hypothesis')) or sorted(opts)==['No','Yes']:
            return opts[y[i]]
    freq = Counter(label(i) for i in ids if label(i) is not None)
    scale = sum(freq.values())/sum(n**.5 for n in freq.values())
    info['weights'] = [scale/freq[label(i)]**.5 if label(i) is not None else 1. for i in ids]
    audit['frequencies'] = freq
    files['meta.json'] = json.dumps(info).encode()
    audit.update(train_ids=ids,replay_ids=replay,hashes={k:sha256(v).hexdigest() for k,v in files.items()})
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(audit['hashes']))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    print(len(ids),len(set(ids)),Counter(info['train_width']),Counter(info['binary']),audit['skipped'])


if __name__=='__main__':
    pack()
