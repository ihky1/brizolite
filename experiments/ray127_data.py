"""Fresh grouped binary prompts. The scoring key and permutation remain local."""
from pathlib import Path
from hashlib import sha256
from random import Random
from zipfile import ZipFile,ZIP_DEFLATED
import json
import numpy as np
from experiments.ray125_data import select, examples, ROOT as OLD
from experiments.ray12_data import BASE,LIMIT,encode

ROOT = Path('runs/ray127')
OUT = Path('checkpoints/ray-v12.7')
KNOWN = ('bank','boolq','rte','science')
TEST = ('bank','boolq','paws','sst')


def paraphrases(task,q):
    value = {'bank':q.removeprefix('Is the customer asking about ').rstrip('?'),
             'rte':q.removeprefix('Does the text entail the following statement? '),
             'science':q.removeprefix('Is this document relevant evidence for the claim: ')}.get(task,q)
    stems = {
        'bank':['Is the intent {}?', 'Is this a request about {}?', 'Does this concern {}?', 'Would you classify this under {}?', 'Is the topic {}?'],
        'boolq':['From the passage, {}','Answer using this source: {}','Based on the text, {}','Using only these facts, {}','Given this information, {}'],
        'rte':['Does this imply {}','Can we conclude that {}','Is this statement supported: {}','Can this be inferred: {}','Is it established that {}'],
        'science':['Is the document relevant to {}','Would this help evaluate {}','Is this evidence related to {}','Does this source address {}','Is this passage relevant to {}']}[task]
    return [prefix+fmt.format(value) for prefix in ('','Please decide. ','Using the context, ','Judge the following. ') for fmt in stems]


def training_group(t,q,rng):
    a,b,c = rng.sample(paraphrases(t,q),3)
    return [q,a,'Is the answer to this question no? '+b,'Would a negative answer be correct here? '+c]


def variants(task,q):
    if task=='bank':
        v = q.removeprefix('Is the customer asking about ').rstrip('?')
        return [f'Would the issue be filed under "{v}"?',f'Is "{v}" an accurate intent label for the message?',
                f'Would assigning the intent "{v}" be a mistake?',f'Is "{v}" the wrong banking category here?']
    if task=='boolq':
        return ['What does the article say — '+q,'Reading this excerpt, would you say yes to: '+q,
                'Is "no" the right response to: '+q,'Does the passage warrant a no rather than a yes to: '+q]
    if task=='paws':
        return ['Do the two sentences mean the same thing?', 'Is the second sentence a paraphrase of the first?',
                'Do the statements differ in meaning?', 'Would calling the sentences equivalent be incorrect?']
    return ['Is the review positive?', 'Does the critic express a favorable view?',
            'Is the review negative?', 'Does the critic express an unfavorable view?']


def fresh(tok,train):
    import pyarrow.parquet as pq
    old = json.loads((OLD/'local.json').read_text())
    rng = Random(7127)
    for t in TEST:
        if t in KNOWN:
            avoid = {d for d,q,y in train[t]+old[t]}
            data = [v for group in examples(t,False) for v in group if v[0] not in avoid]
        else:
            rows = pq.read_table(ROOT/(t+'.parquet')).to_pylist()
            data = [(r['sentence'] if t=='sst' else 'First: '+r['sentence1']+'\nSecond: '+r['sentence2'],'',r['label']) for r in rows]
        rng.shuffle(data)
        seen = set()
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
    from experiments.ray125_data import ROOT as PREV
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    old = json.loads((PREV/'local.json').read_text())
    train = {t:select(tok,t,True,[(d,q) for d,q,y in old[t]]) for t in KNOWN}
    test = list(fresh(tok,train))
    (ROOT/'local.json').write_text(json.dumps(test))
    rng = Random(127)
    pairs,labels = [],[]
    for t in KNOWN:
        rng.shuffle(train[t])
        for d,q,y in train[t][:512]:
            pairs.extend((d,v) for v in training_group(t,q,rng))
            labels.extend((y,y,1-y,1-y))
    meta = {}
    with ZipFile('runs/ray126/tokens.zip') as src, ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        def array(rows):
            arr = np.full((len(rows),LIMIT),-1,dtype='<i4')
            for i,tokids in enumerate(encode(tok,rows)):
                arr[i,:len(tokids)] = tokids
            return arr
        def add(k,a,y=None):
            meta[k] = dict(rows=len(a),tokens_sha256=sha256(a).hexdigest(),at_limit=int((a[:,-1]>=0).sum()))
            z.writestr(k+'.bin',a.tobytes())
            if y is not None:
                meta[k]['labels_sha256'] = sha256(y).hexdigest()
                z.writestr(k+'.y',y)
        def orig(k):
            return np.frombuffer(src.read(k+'.bin'),'<i4').reshape(-1,LIMIT)
        augmented = array(pairs).reshape(-1,4,LIMIT)
        valid = np.where((augmented[:,:,-1]<0).all(1))[0]
        valid = valid[:len(valid)//8*8]
        add('paired',augmented[valid].reshape(-1,LIMIT),np.array(labels,'u1').reshape(-1,4)[valid].tobytes())
        add('replay',orig('general'),src.read('general.y'))
        key = json.loads(Path('runs/ray126/order.json').read_text())
        previous = orig('blind')[np.argsort(key['order'])]
        blind = np.concatenate([array(prompts()),previous])
        order = np.random.default_rng(128).permutation(len(blind))
        add('blind',blind[order])
        (ROOT/'order.json').write_text(json.dumps(order.tolist()))
        # Train rejection on auxiliary language-edit prompts, distinct from both new tasks.
        add('proxy',orig('edits'))
        z.writestr('manifest.json',json.dumps(meta))
    meta['sources'] = {t:sha256((ROOT/(t+'.parquet')).read_bytes()).hexdigest() for t in ('sst','paws')}
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta['paired'],len(set(prompts())))


if __name__=='__main__':
    pack()
