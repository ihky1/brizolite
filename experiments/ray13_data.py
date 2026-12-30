"""Generate unseen formulations and cross facts with criteria."""
from experiments.ray127_data import (Path,sha256,Random,ZipFile,ZIP_DEFLATED,json,np,
    select,examples,OLD,BASE,LIMIT,encode,KNOWN,TEST,ROOT as LAST,paraphrases)

ROOT = Path('runs/ray13')
OUT = Path('checkpoints/ray-v13')


def variants(t,q):
    if t=='bank':
        v = q.removeprefix('Is the customer asking about ').rstrip('?')
        return [f'Does this belong with cases about {v}?',f'Would you route this to the {v} team?',
                f'Is {v} a poor match for this request?',f'Would sending this to the {v} team misclassify it?']
    if t=='boolq':
        return ['On the evidence here, '+q,'Would you respond affirmatively to the question: '+q,
                'Would you respond negatively to the question: '+q,'Would saying yes be an error here: '+q]
    if t=='paws':
        return ['Are these two accounts equivalent in meaning?', 'Do both lines convey the same information?',
                'Is there a meaningful difference between the two lines?', 'Would treating these as identical in meaning be a mistake?']
    return ['Does this reviewer lean positive?', 'Is the overall verdict favorable?',
            'Does this reviewer lean negative?', 'Is the overall verdict unfavorable?']


def counter(count,test):
    rng = Random(313 if test else 13)
    things = ('lantern compass blanket helmet paddle'.split() if test else
              'card pen badge bag book ticket radio pass map stamp'.split())
    names = ('Arlo Edda Niko Liv Uma Tess Cora Dima'.split() if test else
             'Nora Rui Ann Ben Ava Leo Max Zia Kai Dan Ellis Pat'.split())
    for i in range(count):
        a,b = rng.sample(names,2)
        item = rng.choice(things)
        if i%2:
            n = rng.randint(8,90)
            if test:
                docs = [f'The expedition needs {n} units of fuel. {a} packed {v} units.' for v in (n+1,n-1)]
                qs = ['Is the expedition carrying enough fuel?', 'Will the expedition run short of fuel?']
            else:
                docs = [f'{a} has {v} seats. There are {n} guests.' for v in (n+1,n-1)]
                qs = ['Can everyone sit?', 'Will someone lack a seat?']
        else:
            if test:
                docs = [f'{a} and {b} were on duty. The {item} was issued to {who} alone.' for who in (a,b)]
                qs = [f'Was {a} given the {item}?',f'Was {b} given the {item}?']
            else:
                docs = [f'{who} has the only {item}. {other} has nothing.' for who,other in ((a,b),(b,a))]
                qs = [f'Does {who} have the {item}?' for who in (a,b)]
        yield [(d,q) for d in docs for q in qs]
def fresh(tok,train):
    import pyarrow.parquet as pq
    old = json.loads((OLD/'local.json').read_text())
    rng = Random(7130)
    for t in TEST:
        if t in KNOWN:
            avoid = {d for d,q,y in train[t]+old[t]}
            data = [v for group in examples(t,False) for v in group if v[0] not in avoid]
        else:
            rows = pq.read_table(LAST/(t+'.parquet')).to_pylist()
            data = [(r['sentence'] if t=='sst' else 'First: '+r['sentence1']+'\nSecond: '+r['sentence2'],'',r['label']) for r in rows]
        rng.shuffle(data)
        seen = {p[0] for _,g,_ in json.loads((LAST/'local.json').read_text()) for p in g}
        counts = [0,0]
        for d,q,y in data:
            if d in seen or counts[y]>=20:
                continue
            group = [(d,v) for v in variants(t,q)]
            if max(map(len,encode(tok,group)))>=LIMIT:
                continue
            seen.add(d)
            counts[y]+=1
            yield t,group,[y,y,1-y,1-y]
            if counts==[20,20]:
                break
        assert counts==[20,20]


def prompts():
    return [tuple(p) for _,g,_ in json.loads((ROOT/'local.json').read_text()) for p in g]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    old = json.loads((OLD/'local.json').read_text())
    train = {t:select(tok,t,True,[(d,q) for d,q,y in old[t]]) for t in KNOWN}
    test = list(fresh(tok,train))
    seen = set()
    for g in counter(200,True):
        if not seen.intersection(g):
            test.append(('counter',g,[1,0,0,1]))
            seen.update(g)
        if len(test)==200:
            break
    (ROOT/'local.json').write_text(json.dumps(test))
    assert len(set(prompts()))==800
    rng = Random(13)
    groups = []
    for t in KNOWN:
        rng.shuffle(train[t])
        for d,q,y in train[t][:512]:
            a,b = rng.sample(paraphrases(t,q),2)
            v = q.removeprefix('Is the customer asking about ').rstrip('?')
            inverse = {'bank':[f'Is the category {v} incorrect?',f'Is the message unrelated to {v}?'],
                'boolq':['Is the answer no: '+q,'Would it be wrong to say yes to: '+q],
                'rte':['Is it unjustified to infer this? '+q.split('? ',1)[-1],'Does the passage fail to establish this? '+q.split('? ',1)[-1]],
                'science':['Is the document irrelevant to this claim? '+q.split(': ',1)[-1],'Is the source unrelated to this claim? '+q.split(': ',1)[-1]]}[t]
            g = [(d,x) for x in (a,b,*inverse)]
            if max(map(len,encode(tok,g)))<LIMIT:
                groups.append((g,[y,y,1-y,1-y],[0,0,1,1]))
    groups = groups[:len(groups)//8*8]
    n = len(groups)
    groups += [(g,[1,0,0,1],[0,1,0,1] if i%2 else [0]*4) for i,g in enumerate(counter(768,False))]
    tr = [p for g,_,_ in groups for p in g]
    ev = prompts()+[tuple(p) for _,g,_ in json.loads((LAST/'local.json').read_text()) for p in g]
    ev += [(d,q) for rows in old.values() for d,q,y in rows]
    assert set(tr).isdisjoint(ev)
    order = np.random.default_rng(130).permutation(len(ev))
    (ROOT/'order.json').write_text(json.dumps(order.tolist()))
    pairs = tr+[ev[i] for i in order]
    meta = dict(train=len(tr),natural_groups=n,eval=len(ev),texts=sha256(json.dumps(pairs).encode()).hexdigest())
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        def add(k,seq):
            a = np.full((len(seq),LIMIT),-1,dtype='<i4')
            for i,t in enumerate(seq):
                assert len(t)<LIMIT
                a[i,:len(t)] = t
            meta[k] = dict(rows=len(seq),tokens_sha256=sha256(a).hexdigest())
            z.writestr(k+'.bin',a.tobytes())
        add('joint',encode(tok,pairs))
        for i,k in enumerate(('state','criterion')):
            values,idx = np.unique([p[i] for p in pairs],return_inverse=True)
            seq = tok(values.tolist(),add_special_tokens=False,return_attention_mask=False).input_ids
            add(k,[t+[tok.eos_token_id] for t in seq])
            z.writestr(k+'.idx',idx.astype('<i4').tobytes())
        labels = bytes(y for _,ys,pol in groups for y in ys+pol)
        meta['labels'] = sha256(labels).hexdigest()
        z.writestr('labels.bin',labels)
        z.writestr('manifest.json',json.dumps(meta))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta)


if __name__=='__main__':
    pack()
