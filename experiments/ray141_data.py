"""Frozen external tasks, paired interventions and matched replay."""
from experiments.ray14_data import (Path,BASE,LIMIT,read,sha256,Random,defaultdict,json,np,
    ZipFile,ZIP_DEFLATED,encode,candidates,stream,Counter)

ROOT = Path('runs/ray141')
OUT = Path('checkpoints/ray-v14.1')
SOURCES = {
    'news': ('fancyzhx/ag_news','eb185aade064a813bc0b7f42de02595523103ca4','unknown'),
    'entity': ('fancyzhx/dbpedia_14','9abd46cf7fc8b4c64290f26993c540b92aa145ac','cc-by-sa-3.0'),
    'trec': ('CogComp/trec','eb1e45c1ba990fecca7cf84b67ce845edbcf49bf','unknown'),
    'wiki': ('microsoft/wiki_qa','3f104672b5de699878fe7907afc486f0de325eb5','other')}
LABELS = {'news':['World news','Sports','Business','Science and technology'],
          'entity':['Company','Educational institution','Artist','Athlete','Public official','Vehicle',
                    'Building','Natural place','Village','Animal','Plant','Album','Film','Written work'],
          'trec':['Abbreviation','Other entity','Description','Person or group','Location','Number or date']}
QUESTIONS = {'news':'Which section fits the news item?',
             'entity':'What type of entity is described?',
             'trec':'What type of answer does this question seek?'}


def with_choices(q,opts):
    return q+'\nAvailable choices: '+json.dumps(opts,ensure_ascii=False)


def pairs(d,q,opts,joint):
    return candidates(d,with_choices(q,opts) if joint else q,opts)


def external(name,rng):
    import pyarrow.parquet as pq
    rows = pq.read_table(ROOT/(name+'.parquet')).to_pylist()
    rng.shuffle(rows)
    if name=='wiki':
        groups = defaultdict(list)
        for r in rows:
            groups[r['question']].append(r)
        for q,group in groups.items():
            pos,neg = [[r['answer'] for r in group if r['label']==y] for y in (1,0)]
            if pos and neg and pos[0]!=neg[0]:
                yield q,'Which passage answers the question?',[pos[0],neg[0]],0
    else:
        for r in rows:
            labels = LABELS[name]
            y = r.get('label',r.get('coarse_label'))
            if name=='entity':
                labels = [labels[y]]+rng.sample([v for i,v in enumerate(labels) if i!=y],3)
                y = 0
            yield r.get('text',r.get('content')).strip(),QUESTIONS[name],labels,y


def freeze(tok):
    rng = Random(141)
    selected = []
    skipped = Counter()
    for name in SOURCES:
        used = set()
        for d,q,opts,y in external(name,rng):
            ids = rng.sample(range(len(opts)),len(opts))
            opts = [opts[i] for i in ids]
            if d in used or max(map(len,encode(tok,pairs(d,q,opts,True))))>=LIMIT:
                skipped[name]+=1
                continue
            used.add(d)
            selected.append([name,d,q,opts,ids.index(y)])
            if len(used)==80:
                break
        assert len(used)==80,(name,len(used))
    (ROOT/'external.json').write_text(json.dumps(selected))
    print(skipped)
    return dict(skipped=skipped,sources={k:[*v,sha256((ROOT/(k+'.parquet')).read_bytes()).hexdigest()]
        for k,v in SOURCES.items()},digest=sha256((ROOT/'external.json').read_bytes()).hexdigest())


def interventions(rng):
    for i in range(256):
        names = rng.sample(['Ada','Ivo','Ben','Leo','Mia','Zoe','Eli','Fay','Uma','Max'],4)
        roles = rng.sample(['design','planning','sales','review','research','editing','testing','training'],4)
        a,b,c,d = rng.sample(range(4),4)
        changed = names.copy()
        changed[a],changed[b] = names[b],names[a]
        order = rng.sample(range(4),4)
        opts = rng.sample(names,4)
        def row(people,j):
            if i%2:
                text = ' '.join(f'{people[k]} handles {roles[k]}.' for k in order)
                q = f'Who handles {roles[j]}?'
            else:
                text = ' '.join(f'{roles[k].title()} was assigned to {people[k]}.' for k in order)
                q = f'Who is responsible for {roles[j]}?'
            return text,q,opts,opts.index(people[j])
        yield [row(names,a),row(changed,a),row(names,c),row(changed,c)]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    audit = freeze(tok)
    rng = Random(17)
    cases = read(ROOT/'external.json')
    train = [r for g in interventions(rng) for r in g]
    extra = []
    for s in read('docs/RAY_TRAIN.json')+read('docs/RAY_TASKS.json'):
        if s['repo'] not in ('tau/commonsense_qa','allenai/ai2_arc','allenai/quartz','jinaai/negation-dataset'):
            continue
        count = 0
        for r in stream(s):
            opts = r['options']
            ids = rng.sample(range(len(opts)),len(opts))
            row = (r['context'],r['question'],[opts[i] for i in ids],ids.index(r['index']))
            if len(opts)==4 and max(map(len,encode(tok,pairs(*row[:3],True))))<LIMIT:
                extra.append(row)
                count+=1
                if count==128:
                    break
            if len(opts)!=4 and s['repo']!='allenai/ai2_arc':
                break
    assert len(extra)==128
    train += extra
    def matrix(rows,joint):
        ts = encode(tok,[p for d,q,opts,y in rows for p in pairs(d,q,opts,joint)])
        assert max(map(len,ts))<LIMIT
        a = np.full((len(ts),LIMIT),-1,dtype='<i4')
        for i,t in enumerate(ts):
            a[i,:len(t)] = t
        return a
    arrays = {}
    for mode in ('solo','joint'):
        arrays[mode] = matrix(train,mode=='joint')
        arrays[mode+'_test'] = matrix([r[1:] for r in cases],mode=='joint')
    with ZipFile('runs/ray14/tokens.zip') as old:
        def arr(k):
            return np.frombuffer(old.read(k+'.bin'),'<i4').reshape(-1,LIMIT)
        inv = np.argsort(read('runs/ray14/local.json')['order'])
        arrays['retention'] = arr('blind')[inv][-1280:]
        idx = np.array([i*768+j for i in range(4) for j in rng.sample(range(768),256)])
        arrays['replay'] = arr('1')[idx]
        arrays['binary'] = np.frombuffer(old.read('1.y'),'u1')[idx]
    arrays['targets'] = np.array([r[-1] for r in train],dtype='u1')
    def unique(keys):
        return {r.tobytes() for k in keys for r in arrays[k]}
    assert not unique(['solo','joint','replay']) & unique(['solo_test','joint_test','retention'])
    order = np.random.default_rng(141).permutation(len(arrays['solo_test']))
    for k in ('solo_test','joint_test'):
        arrays[k] = arrays[k][order]
    audit.update(order=order.tolist(),parent=sha256(Path('checkpoints/ray-v14/relative.safetensors').read_bytes()).hexdigest(),
                 hashes={k:sha256(a.tobytes()).hexdigest() for k,a in arrays.items()})
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for k,a in arrays.items():
            z.writestr(k+'.bin',a.tobytes())
        z.writestr('manifest.json',json.dumps(audit['hashes']))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    print({k:v.shape for k,v in arrays.items()})


if __name__=='__main__':
    pack()
