"""Typed supervision. All S1MB targets stay on the host."""
from experiments.ray162_data import read,sha256,np,json,Random,pq,ZipFile,ZIP_DEFLATED,convert,reorder,normalize
from experiments.ray162_s1mb import SETS,DATA
from experiments.ray17_format import TYPES,render,letters,encode,tokenizer
from pathlib import Path

ROOT = Path('runs/ray17')
OUT = Path('checkpoints/ray-v17')
EXTRA = ['hans','logical_entailment','patent_similarity','s1mb-generalization-diverse-score']
TASKS = [*SETS,*EXTRA]


def source(k):
    return ROOT.parent/'ray162'/f's1-{k}.parquet' if k in SETS else ROOT/(k+'.parquet')


def mosaic():
    rows = []
    for k in TASKS:
        table = pq.read_table(source(k))
        assert len(table)==100
        for r in table.to_pylist():
            x = r['input']
            d, = x['decisions']
            t, = r['targets']
            assert not d['documents'] and not d['system_prompt'] and d['id']==t['decision_id']
            opts = d['criteria']
            kind = d['type']
            if kind=='noul':
                opts = sorted(opts,key=lambda a:a['id']!='true')
                assert [a['id'] for a in opts]==['true','false']
                labels = ['Yes','No']
            elif kind=='score':
                opts = sorted(opts,key=lambda a:a['value'])
                values = np.array([a['value'] for a in opts])
                assert np.allclose((values-values.min())/np.ptp(values),np.linspace(0,1,len(opts)))
                labels = list(range(len(opts)))
            else:
                labels = [a['id'] for a in opts]
            options = [f"{label}: {render(json.loads(a['description_json']))}" for label,a in zip(labels,opts)]
            assert 1. in t['probabilities']
            y = [a['id'] for a in opts].index(t['ids'][t['probabilities'].index(1.)])
            rows.append((kind,json.loads(x['state_json']),json.loads(d['instructions_json']),options,y))
    return rows


def choice(d,q,o,y):
    return 'choice',d,q,[f'{i}: {a}' for i,a in enumerate(o)],y


def split(test):
    rng = Random(170)
    seen = {normalize(render(r[1])) for r in test}
    train,cal = [],[]
    for k in ['science','duplicates','grammar','stsb']:
        path = ROOT/'stsb.parquet' if k=='stsb' else ROOT.parent/'ray162'/(k+'.parquet')
        table = pq.read_table(path)
        indices = list(range(len(table)))
        rng.shuffle(indices)
        part = []
        for i in indices:
            r = table.slice(i,1).to_pylist()[0]
            if k=='stsb':
                d = r['sentence1']+'\n'+r['sentence2']
                q = 'How similar are these sentences in meaning?'
                options = ['unrelated','same topic only','some details in common','mostly similar','nearly equivalent','equivalent']
                row = ('score',d,q,[f'{j}: {s}' for j,s in enumerate(options)],int(round(r['label'])))
            else:
                d,q,o,y = convert(k,r)
                if not all(o) or len(set(o))!=len(o):
                    continue
                row = choice(*reorder(rng,d,q,o,y)) if k=='science' else ('noul',d,q,['Yes: yes','No: no'],1-y)
            key = normalize(d)
            if not key or key in seen or len(d)+sum(map(len,row[3]))>540:
                continue
            seen.add(key)
            part.append(row)
            if len(part)==1664:
                break
        assert len(part)==1664
        train.extend(part[:1536])
        cal.extend(part[1536:])
    rng.shuffle(train)
    return train,cal


def pack():
    models = {}
    for key in ('base','know'):
        m = read(ROOT/(key+'.json'))
        files = {f['rfilename']:f.get('lfs',{}).get('sha256',f['blobId']) for f in m['siblings']
                 if f['rfilename'].endswith('.safetensors') or f['rfilename'] in
                 ('config.json','model.safetensors.index.json','tokenizer.json','chat_template.jinja')}
        models[key] = dict(repo=m['id'],revision=m['sha'],license=m['cardData']['license'],files=files)
    for k in ('tokenizer.json','chat_template.jinja'):
        assert models['base']['files'][k]==models['know']['files'][k]
    (OUT/'models.json').write_text(json.dumps(models,indent=2))
    tok = tokenizer(ROOT/'base')
    test = mosaic()+[choice(d,q,o,y) for _,d,q,o,y in read('runs/ray162/external.json')]
    train,cal = split(test)
    rows = train+cal+test
    info = dict(splits=list(map(len,[train,cal,test])),letters=letters(tok),types=[TYPES.index(r[0]) for r in rows],
                widths=[len(r[3]) for r in rows],labels=[r[-1] for r in train+cal])
    raw = {}
    for key in ('once','twice'):
        ids = [encode(tok,*r[:-1],twice=key=='twice') for r in rows]
        info[key] = list(map(len,ids))
        print(key,len(ids),sum(info[key]),max(info[key]),flush=True)
        raw[key+'.bin'] = np.concatenate(ids).astype('<i4').tobytes()
        hashes = [sha256(np.array(v,dtype='<i4').tobytes()).digest() for v in ids]
        assert not set(hashes[:6144])&set(hashes[6144:])
        assert not set(hashes[6144:6656])&set(hashes[6656:])
    raw['meta.json'] = json.dumps(info).encode()
    audit = dict(splits=info['splits'],s1mb_revision=DATA,sets={k:sha256(source(k).read_bytes()).hexdigest() for k in TASKS},
                 test_sha256=sha256(json.dumps(test).encode()).hexdigest(),stsb=dict(**read(ROOT/'stsb.json'),sha256=sha256((ROOT/'stsb.parquet').read_bytes()).hexdigest()),
                 hashes={k:sha256(v).hexdigest() for k,v in raw.items()})
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)


if __name__=='__main__':
    pack()
