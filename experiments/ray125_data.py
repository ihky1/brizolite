"""Reproducible public text panels and separate training examples."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
import numpy as np
from experiments.ray12_data import BASE,LIMIT,encode

ROOT = Path('runs/ray125')
OUT = Path('checkpoints/ray-v12.5')
TASKS = ('bank','boolq','rte','science')
DATA = Path('runs/prism10')


def banking(train,rng):
    with (ROOT/('train.csv' if train else 'test.csv')).open() as f:
        rows = list(csv.DictReader(f))
    cats = sorted(set(r['category'] for r in rows))
    rng.shuffle(rows)
    for r in rows:
        d,y = r['text'],r['category']
        if re.search(r'@|\d{5,}|https?://',d):
            continue
        overlap = lambda c: len(set(c.split('_')) & set(y.split('_')))
        options = [c for c in cats if c!=y]
        rng.shuffle(options)
        neg = max(options,key=overlap)
        yield [(d,'Is the customer asking about '+c.replace('_',' ')+'?',int(c==y)) for c in (y,neg)]


def science(train,rng):
    with ZipFile(DATA/'scifact.zip') as z:
        def read(k):
            return list(map(json.loads,z.read('scifact/'+k+'.jsonl').splitlines()))
        docs = {d['_id']:d['title']+' '+d['text'] for d in read('corpus')}
        queries = {d['_id']:d['text'] for d in read('queries')}
        gold = defaultdict(list)
        for line in z.read('scifact/qrels/'+('train' if train else 'test')+'.tsv').decode().splitlines()[1:]:
            q,d,v = line.split()
            if int(v)>0:
                gold[q].append(d)
    terms = lambda s:set(re.findall(r'[a-z]{4,}',s.lower()))
    index = {d:terms(t) for d,t in docs.items()}
    keys = list(gold)
    rng.shuffle(keys)
    for k in keys:
        q = queries[k]
        pos = gold[k][0]
        words = terms(q)
        neg = max((d for d in docs if d not in gold[k]),key=lambda d:len(words & index[d]))
        yield [(' '.join(docs[d].split()[:63]),'Is this document relevant evidence for the claim: '+q,int(d==pos))
               for d in (pos,neg)]


def examples(task,train):
    rng = Random(125+int(train))
    if task in ('bank','science'):
        yield from (banking if task=='bank' else science)(train,rng)
        return
    if task=='rte':
        with ZipFile('runs/ray8/RTE.zip') as z:
            rows = list(map(json.loads,z.read('RTE/'+('train' if train else 'val')+'.jsonl').splitlines()))
        data = [(r['premise'],'Does the text entail the following statement? '+r['hypothesis'],int(r['label']=='entailment')) for r in rows]
    else:
        with ZipFile(DATA/'boolq.zip') as z:
            rows = list(map(json.loads,z.read('BoolQ/train.jsonl').splitlines())) if train else list(map(json.loads,(DATA/'boolq.jsonl').read_text().splitlines()))
        data = [(r['passage'],r['question']+'?',int(r['label'])) for r in rows]
    rng.shuffle(data)
    for row in data:
        yield [row]


def select(tok,task,train=False,exclude=()):
    n = dict(bank=2048,boolq=2048,rte=768,science=512)[task] if train else 80
    seen = set(exclude)
    counts = [0,0]
    rows = []
    for group in examples(task,train):
        if any((d,q) in seen or counts[y]>=n for d,q,y in group):
            continue
        if any(len(x)>=LIMIT for x in encode(tok,[(d,q) for d,q,y in group])):
            continue
        for d,q,y in group:
            seen.add((d,q))
            rows.append((d,q,y))
            counts[y]+=1
        if counts==[n,n]:
            return rows
    raise ValueError((task,counts))


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    meta = {}
    local = {}
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for task in TASKS:
            test = select(tok,task)
            local[task] = test
            train = select(tok,task,True,[(d,q) for d,q,y in test])
            for k,rows in [(task,test),(task+'_train',train)]:
                pairs = [(d,q) for d,q,y in rows]
                a = np.full((len(rows),LIMIT),-1,dtype='<i4')
                for i,t in enumerate(encode(tok,pairs)):
                    a[i,:len(t)] = t
                meta[k] = dict(rows=len(rows),digest=sha256(json.dumps(pairs).encode()).hexdigest(),
                               tokens_sha256=sha256(a).hexdigest())
                z.writestr(k+'.bin',a.tobytes())
                if k!=task:
                    labels = bytes(y for d,q,y in rows)
                    z.writestr(k+'.y',labels)
                    meta[k]['labels_sha256'] = sha256(labels).hexdigest()
            print(task,len(train),flush=True)
        with ZipFile('runs/ray124/tokens.zip') as old:
            for k,v in json.loads(old.read('manifest.json')).items():
                if k in ('probe','transfer','fresh'):
                    meta[k] = v
                    z.writestr(k+'.bin',old.read(k+'.bin'))
            z.writestr('probe.actions',old.read('probe.actions'))
            ids = np.random.default_rng(17).choice(12000,1500,replace=False)
            world = np.frombuffer(old.read('train.bin'),'<i4').reshape(-1,11,LIMIT)[ids,:6].copy()
            labels = np.frombuffer(old.read('train.y'),'u1').reshape(-1,6)[ids,1:].copy()
            actions = np.frombuffer(old.read('train.actions'),'u1').reshape(-1,5)[ids]
            meta['world'] = dict(rows=len(ids)*6,tokens_sha256=sha256(world).hexdigest(),
                                 labels_sha256=sha256(labels).hexdigest(),actions_sha256=sha256(actions).hexdigest())
            z.writestr('world.bin',world.tobytes())
            z.writestr('world.actions',actions.tobytes())
            z.writestr('world.y',labels.tobytes())
        z.writestr('manifest.json',json.dumps(meta))
    (ROOT/'local.json').write_text(json.dumps(local))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    files = [ROOT/'train.csv',ROOT/'test.csv',DATA/'boolq.zip',DATA/'boolq.jsonl',DATA/'scifact.zip',Path('runs/ray8/RTE.zip')]
    (OUT/'sources.json').write_text(json.dumps({str(p):sha256(p.read_bytes()).hexdigest() for p in files},indent=2))


def prompts():
    rows = json.loads((ROOT/'local.json').read_text())
    return [(d,q) for k in TASKS for d,q,_ in rows[k]]


if __name__=='__main__':
    pack()
