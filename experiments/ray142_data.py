"""Public train pool and four withheld sources. Keep external labels local."""
from itertools import islice
from experiments.ray14_data import (Path,BASE,LIMIT,read,sha256,Random,json,np,ZipFile,
    ZIP_DEFLATED,encode,candidates,stream,Counter,HELD,SKIP)

ROOT = Path('runs/ray142')
OUT = Path('checkpoints/ray-v14.2')
SOURCES = {
    'piqa': ('ybisk/piqa','2e8ac2dffd59bac8c3c6714948f4c551a0848bb0','unknown','validation'),
    'sciq': ('allenai/sciq','2c94ad3e1aafab77146f384e23536f97a4849815','cc-by-nc-3.0','test'),
    'cola': ('nyu-mll/glue','bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c','other','cola/validation'),
    'poem': ('google-research-datasets/poem_sentiment','685b95a2787a869b7bae6c4480810f57fe23b48e','cc-by-4.0','test')}


def convert(k,r):
    if k=='piqa':
        return r['goal'],'Which solution better achieves the goal?',[r['sol1'],r['sol2']],r['label']
    if k=='sciq':
        return r['question'],'Which answer is correct?',[r['correct_answer']]+[r['distractor'+str(i)] for i in range(1,4)],0
    if k=='cola':
        return r['sentence'],'How acceptable is this sentence in English grammar?',['Unacceptable','Acceptable'],r['label']
    return r['verse_text'],'Which sentiment does this verse express?',['Negative','Positive','Neutral','Mixed'],r['label']


def reorder(rng,d,q,opts,y):
    idx = rng.sample(range(len(opts)),len(opts))
    return d,q,[opts[i] for i in idx],idx.index(y)


def matrix(tok,rows,joint=False):
    from experiments.ray141_data import pairs
    tokens = encode(tok,[p for d,q,opt,_ in rows for p in pairs(d,q,opt,joint)])
    a = np.full((len(tokens),LIMIT),-1,dtype='<i4')
    for i,t in enumerate(tokens):
        a[i,:len(t)] = t
    return a


def freeze(tok):
    import pyarrow.parquet as pq
    rng = Random(142)
    cases = []
    skipped = Counter()
    for k in SOURCES:
        items = pq.read_table(ROOT/(k+'.parquet')).to_pylist()
        rng.shuffle(items)
        seen = set()
        for r in items:
            row = reorder(rng,*convert(k,r))
            d,q,opts,y = row
            if (not d.strip() or d in seen or len(set(s.strip().lower() for s in opts))!=len(opts)
                    or any(not s.strip() for s in opts) or (matrix(tok,[row],True)[:,-1]>=0).any()):
                skipped[k]+=1
                continue
            seen.add(d)
            cases.append([k,*row])
            if len(seen)==80:
                break
        assert len(seen)==80
    (ROOT/'external.json').write_text(json.dumps(cases))
    return cases,dict(skipped=skipped,sources={k:[*v,sha256((ROOT/(k+'.parquet')).read_bytes()).hexdigest()]
        for k,v in SOURCES.items()},digest=sha256((ROOT/'external.json').read_bytes()).hexdigest())


def public(tok,excluded):
    rng = Random(17)
    counts = Counter()
    train = []
    for s in read('docs/RAY_TRAIN.json')+read('docs/RAY_TASKS.json'):
        repo = s['repo']
        name = s['config'] if repo=='tasksource/bigbench' else repo
        if name in HELD|SKIP or repo not in {'tasksource/bigbench','stanfordnlp/snli','allenai/ai2_arc',
                'allenai/quartz','tau/commonsense_qa','allenai/qasc','jinaai/negation-dataset',
                'PolyAI/banking77','google-research-datasets/go_emotions','rajpurkar/squad_v2'}:
            continue
        pool = list(islice(stream(s),1600))
        rng.shuffle(pool)
        rows = []
        for r in pool:
            d,q,opts,y = (r[k] for k in ('context','question','options','index'))
            if (d or q).strip().lower() in excluded:
                continue
            if len(opts)>6:
                if repo=='tasksource/bigbench':
                    continue
                opts = [opts[y]]+rng.sample([v for i,v in enumerate(opts) if i!=y],4)
                y = 0
            if repo=='stanfordnlp/snli':
                q = 'Relation to this hypothesis: '+q
            if repo=='PolyAI/banking77':
                opts = [v.replace('_',' ') for v in opts]
                q = 'Which customer intent fits this message?'
            rows.append(reorder(rng,d,q,opts,y))
            if len(rows)>=550:
                break
        if not rows:
            continue
        a = matrix(tok,rows)
        off = 0
        for row in rows:
            d,q,opts,y = row
            end = off+len(opts)
            key = (d or q).strip().lower()
            if key not in excluded and (a[off:end,-1]<0).all() and sum(map(len,opts))<420:
                train.append(row)
                counts[name]+=1
                excluded.add(key)
            off = end
            if counts[name]>=(128 if repo=='tasksource/bigbench' else 320):
                break
    rng.shuffle(train)
    return train,counts


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    cases,audit = freeze(tok)
    old = read('runs/ray141/external.json')
    train,counts = public(tok,{d.strip().lower() for _,d,q,opts,y in cases+old})
    tests = [r[1:] for r in cases+old]
    arrays = {'train':matrix(tok,train),'test':matrix(tok,tests),'visible':matrix(tok,tests,True)}
    for k,a in arrays.items():
        assert (a[:,-1]<0).all(),k
    assert not {r.tobytes() for r in arrays['train']} & {r.tobytes() for r in arrays['test']}
    meta = dict(train_width=[len(r[2]) for r in train],gold=[r[3] for r in train],
                test_width=[len(r[2]) for r in tests])
    files = {k+'.bin':a.tobytes() for k,a in arrays.items()}
    files['teach.json'] = json.dumps([r[:3] for r in train]).encode()
    files['meta.json'] = json.dumps(meta).encode()
    audit.update(counts=counts,train=len(train),rows=len(arrays['train']),
        hashes={k:sha256(v).hexdigest() for k,v in files.items()},
        parents={k:sha256(Path('checkpoints/ray-v14.1',k+'.safetensors').read_bytes()).hexdigest()
                 for k in ('single','combined')})
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(audit['hashes']))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    print(counts,len(train),len(arrays['train']),audit['skipped'])


if __name__=='__main__':
    pack()
