"""Fresh inputs plus immutable panels. No evaluation answers in the training archive."""
from experiments.ray143_data import (Path,BASE,read,sha256,Random,json,np,ZipFile,
    ZIP_DEFLATED,Counter,matrix,reorder,LIMIT,convert,SOURCES)
from experiments.ray14_data import candidates,encode

ROOT = Path('runs/ray144')
OUT = Path('checkpoints/ray-v14.4')
MAX = 320


def question(d,q,opts,alternate=False):
    if not 2<=len(opts)<=6 or len({o.strip().casefold() for o in opts})!=len(opts) or any(not o.strip() for o in opts):
        raise ValueError('Provide two to six distinct options')
    choices = '\n'.join(f'{chr(65+i)}. {opt}' for i,opt in enumerate(opts))
    if alternate:
        return f'{d}\n{q}\n{choices}\nSelect the correct answer. Respond with its letter only.'
    return f'Context: {d}\n{q}\n{choices}\nAnswer with the letter of the best option only.'


def tokens(tok,rows):
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
        add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    items = [pre+question(*r)+post for r in rows]
    return tok(items,add_special_tokens=False,return_attention_mask=False).input_ids


def pad(rows):
    a = np.full((len(rows),MAX),-1,dtype='<i4')
    for i,r in enumerate(rows):
        if len(r)>MAX:
            raise ValueError('Over token limit')
        a[i,:len(r)] = r
    return a


def fresh(tok,old):
    import pyarrow.parquet as pq
    rng = Random(144)
    seen = {d.strip().casefold() for k,d,q,opts,y in old}
    cases = []
    audit = read('checkpoints/ray-v14.3/data.json')
    for k in SOURCES:
        path = ROOT.parent/'ray143'/(k+'.parquet')
        assert sha256(path.read_bytes()).hexdigest()==audit['sources'][k][-1]
        rows = pq.read_table(path).to_pylist()
        rng.shuffle(rows)
        count = Counter()
        for r in rows:
            d,q,opts,y = reorder(rng,*convert(k,r))
            if d.strip().casefold() in seen or len(set(v.strip().casefold() for v in opts))!=len(opts):
                continue
            if k in ('mrpc','wic') and count[opts[y]]>=40:
                continue
            if max(map(len,encode(tok,candidates(d,q,opts))))>=LIMIT:
                continue
            seen.add(d.strip().casefold())
            count[opts[y]]+=1
            cases.append([k,d,q,opts,y])
            if sum(count.values())==80:
                break
        assert sum(count.values())==80
    return cases


def replay(tok,raw,ys,ids):
    result = []
    for i in ids:
        row = raw[i]
        text = tok.decode(row[row>=0].tolist())
        q,d = text.split('Question: ',1)[1].split('<|im_end|>')[0].split('\nContext: ',1)
        result.append((d,q,['No','Yes'],[1-ys[i],ys[i]]))
    return result


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    old = sum([read(f'runs/ray{i}/external.json') for i in (143,142,141)],[])
    cases = fresh(tok,old)
    (ROOT/'external.json').write_text(json.dumps(cases))
    audit = dict(digest=sha256((ROOT/'external.json').read_bytes()).hexdigest())
    test = [r[1:4] for r in cases+old]
    ev = pad(tokens(tok,[(d,q,v) for d,q,opts in test for v in (opts,opts[::-1])]))
    with ZipFile('runs/ray143/tokens.zip') as z:
        def get(name):
            raw = z.read(name)
            assert sha256(raw).hexdigest()==read('checkpoints/ray-v14.3/data.json')['hashes'][name]
            return raw
        meta = json.loads(get('meta.json'))
        legacy = matrix(tok,[r[1:] for r in cases]).tobytes()+get('test.bin')
        replay_rows = np.frombuffer(get('replay.bin'),'<i4').reshape(-1,LIMIT)
    with ZipFile('runs/ray142/tokens.zip') as z:
        raw = z.read('teach.json')
        assert sha256(raw).hexdigest()==read('checkpoints/ray-v14.2/data.json')['hashes']['teach.json']
        texts = json.loads(raw)
    split = read('checkpoints/ray-v14.3/data.json')
    rng = Random(17)
    chosen = [i for w in (2,3,4,5) for i in rng.sample([j for j,k in enumerate(meta['train_width']) if k==w],256)]
    train = []
    for i in chosen:
        d,q,opts = texts[split['train_ids'][i]]
        train.append((d,q,opts,[.5*(int(j==meta['gold'][i])+p) for j,p in enumerate(meta['soft'][i])]))
    replay_ids = [i for t in range(4) for y in (0,1) for i in rng.sample(
        [j for j,k in enumerate(split['replay_ids']) if k//768==t and meta['binary'][j]==y],96)]
    train.extend(replay(tok,replay_rows,meta['binary'],replay_ids))
    views,targets = [],[]
    for d,q,opts,target in train:
        ids = rng.sample(range(len(opts)),len(opts))
        labels = [opts[i] for i in ids]
        views.extend([(d,q,labels),(d,q,labels[::-1],True)])
        targets.append([target[i] for i in ids])
    tr = pad(tokens(tok,views))
    assert not {r.tobytes() for r in tr} & {r.tobytes() for r in ev}
    labels = [tok.encode(c,add_special_tokens=False) for c in 'ABCDEF']
    assert all(len(t)==1 for t in labels)
    info = dict(widths=[len(opts) for d,q,opts in test],targets=targets,letters=[t[0] for t in labels])
    files = {'train.bin':tr.tobytes(),'eval.bin':ev.tobytes(),'legacy.bin':legacy,'meta.json':json.dumps(info).encode()}
    audit.update(chosen=chosen,replay=replay_ids,hashes={k:sha256(v).hexdigest() for k,v in files.items()})
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(audit['hashes']))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    print(len(train),len(test),Counter(info['widths']),max((tr!=-1).sum(1)),max((ev!=-1).sum(1)))


if __name__=='__main__':
    pack()
