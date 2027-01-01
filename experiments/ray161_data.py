"""Frozen new public cases and training-only specialist data."""
from experiments.ray153_data import Path,Random,Counter,read,sha256,json,pq,BASE,convert as recent,reorder
from experiments.ray143_data import convert as semantics
from experiments.ray142_data import convert as physical
from experiments.ray15_data import convert as social
from experiments.ray16_pack import test_rows,direct,ZipFile,ZIP_DEFLATED,np

ROOT = Path('runs/ray161')
OUT = Path('checkpoints/ray-v16.1')
FILES = dict(tweet='153',winogrande='143',wic='143',copa='161',piqa='142',
             hella='153',social='15',openbook='143',irony='161',word='161',wino='161')


def convert(k,r):
    if k=='copa':
        q = 'What was the most plausible cause?' if r['question']=='cause' else 'What was the most plausible effect?'
        return r['premise'],q,[r['choice1'],r['choice2']],r['label']
    if k=='social':
        return social(k,r,None,None)
    if k=='piqa':
        return physical(k,r)
    if k in ('tweet','irony','hella'):
        return recent('tweet' if k=='irony' else k,r)
    return semantics(dict(word='wic',wino='winogrande').get(k,k),r)


def normalize(d):
    return ' '.join(d.casefold().split())


def freeze(tok):
    rng = Random(161)
    old = test_rows()
    seen = {normalize(d or q) for t,d,q,o,y in old}
    fresh,focus,sources = [],[],{}
    for k,v in FILES.items():
        path = ROOT.parent/('ray'+v)/(k+'.parquet')
        src = read(ROOT/(k+'.json')) if v=='161' else dict(manifest={
            '143':'ray-v14.3/data.json','142':'ray-v14.2/data.json','15':'ray-v15/external.json',
            '153':'ray-v15.3/external.json'}[v])
        sources[k] = dict(**src,sha256=sha256(path.read_bytes()).hexdigest())
        pool = pq.read_table(path).to_pylist()
        rng.shuffle(pool)
        limit = dict(irony=2200,word=4800,wino=5000).get(k,80)
        counts = Counter()
        for r in pool:
            d,q,o,y = convert(k,r)
            key = normalize(d or q)
            if not key or key in seen or len(set(map(normalize,o)))!=len(o) or any(not s.strip() for s in o):
                continue
            if k in ('tweet','wic','irony','word') and counts[y]>=limit//2:
                continue
            if len(tok.encode(direct(d,q,o),add_special_tokens=False))>210:
                continue
            seen.add(key)
            counts[y]+=1
            (fresh if limit==80 else focus).append([k,*reorder(rng,d,q,o,y)])
            if sum(counts.values())==limit:
                break
        print(k,counts,flush=True)
        assert sum(counts.values())==limit
    raw = json.dumps(fresh).encode()
    (ROOT/'external.json').write_bytes(raw)
    (OUT/'external.json').write_text(json.dumps(dict(digest=sha256(raw).hexdigest(),sources=sources),indent=2))
    rng.shuffle(focus)
    return focus,fresh,old


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    focus,fresh,old = freeze(tok)
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    def encode(rows):
        return tok([pre+direct(d,q,o)+post for t,d,q,o,y in rows],add_special_tokens=False,
                   return_attention_mask=False).input_ids
    test = fresh+old
    ids = encode(focus)
    labels = [r[-1] for r in focus]
    widths = [len(r[3]) for r in focus]
    with ZipFile('runs/ray15/tokens.zip') as archive:
        def checked(key):
            raw = archive.read(key)
            assert sha256(raw).hexdigest()==read('checkpoints/ray-v15/data.json')['hashes'][key]
            return raw
        meta = json.loads(checked('meta.json'))
        values = np.frombuffer(checked('direct.bin'),'<i4')
    ends = np.cumsum([0]+meta['lengths']['direct'])
    exclude = {normalize(d or q) for t,d,q,o,y in focus+test}
    n,c,_ = meta['splits']
    for start,stop,goal in [(0,n,100000),(n,n+c,102048)]:
        for i in range(start,stop,1024):
            chunk = [values[ends[j]:ends[j+1]] for j in range(i,min(stop,i+1024))]
            for j,text in enumerate(tok.batch_decode([a.tolist() for a in chunk]),i):
                context = text.split('Context: ',1)[1].split('\n',1)[0]
                if normalize(context) in exclude:
                    continue
                ids.append(values[ends[j]:ends[j+1]])
                labels.append(meta['labels'][j])
                widths.append(meta['widths'][j])
                if len(ids)==goal:
                    break
            if len(ids)==goal:
                break
        assert len(ids)==goal
    ids.extend(encode(test))
    widths.extend(len(r[3]) for r in test)
    info = dict(splits=[100000,2048,len(test)],labels=labels,widths=widths,lengths=list(map(len,ids)),
                ids=meta['ids'][:6],teacher_n=16384)
    assert len(labels)==102048 and len(ids)==len(widths)==105888 and max(widths)<=6
    raw = {'meta.json':json.dumps(info).encode(),'direct.bin':np.concatenate(ids).astype('<i4').tobytes()}
    audit = dict(splits=info['splits'],train_tokens=sum(info['lengths'][:100000]),maximum=max(info['lengths']),
                 hashes={k:sha256(v).hexdigest() for k,v in raw.items()},
                 test_sha256=sha256(json.dumps(test).encode()).hexdigest())
    print(audit)
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)


if __name__=='__main__':
    pack()
