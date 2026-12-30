"""One candidate representation. Evaluation metadata stays local."""
import itertools
from collections import Counter, defaultdict
from experiments.ray12_data import BASE, LIMIT, Random, ZipFile, ZIP_DEFLATED, Path, json, np, sha256, encode
from experiments.ray96_stream import stream

ROOT = Path('runs/ray14')
OUT = Path('checkpoints/ray-v14')
HELD = {'date_understanding','navigate','tracking_shuffled_objects','ruin_names',
        'logical_deduction','snarks'}
SKIP = {'temporal_sequences','logic_grid_puzzle','irony_identification','reasoning_about_colored_objects',
        'logical_sequence','penguins_in_a_table','key_value_maps'}
TASKS = ('bank','boolq','rte','science')


def candidates(context,criterion,options):
    if len(options)<2 or len(set(s.strip().casefold() for s in options))!=len(options) or any(not s.strip() for s in options):
        raise ValueError('Need distinct nonempty candidates')
    return [(context,criterion+'\nIs this the correct choice? '+s) for s in options]


def policies(rng):
    # All four attributes matter. Different priority/sign tuples induce distinct total orders.
    fields = ['range','speed','comfort','power']
    rules = list(itertools.product(itertools.permutations(range(4)),itertools.product((-1,1),repeat=4)))
    cards = list(itertools.product(range(4),repeat=4))
    for order,sign in rng.sample(rules,192):
        q = 'Choose by priority, breaking ties in this order: '+', then '.join(
            ('higher ' if sign[i]>0 else 'lower ')+fields[i] for i in order)+'.'
        for _ in range(12):
            items = rng.sample(cards,rng.randint(2,5))
            best = max(range(len(items)),key=lambda j:tuple(items[j][i]*sign[i] for i in order))
            yield '',q,[', '.join(f'{k} {v}' for k,v in zip(fields,x)) for x in items],best


def novel(rng):
    for _ in range(96):
        names = rng.sample('ABCDEFGH',5)
        circle = names[:]
        rng.shuffle(names)
        k = rng.randint(1,4)
        start = rng.randrange(5)
        yield 'ring',('Clockwise order: '+', '.join(circle),
            f'Start on {circle[start]}. Move {k} places clockwise, wrapping around. Where do you land?',
            names,names.index(circle[(start+k)%5]))
        a,b,c,d,e = names
        edges = [f'{a} to {b}',f'{b} to {c}',f'{d} to {a}',f'{a} to {e}']
        rng.shuffle(edges)
        options = [b,c,d,e]
        rng.shuffle(options)
        yield 'two_hops',('One-way links: '+', '.join(edges),
            f'Which node can you reach in exactly two moves from {a}?',options,options.index(c))


def read(path):
    return json.loads(Path(path).read_text())


def archived():
    for name,file,key in [('ray126','blind.bin','order'),('ray13','joint.bin',None)]:
        path = Path('runs')/name
        order = read(path/'order.json')
        if key:
            order = order[key]
        with ZipFile(path/'tokens.zip') as z:
            arr = np.frombuffer(z.read(file),'<i4').reshape(-1,LIMIT)
            yield arr[-len(order):][np.argsort(order)][:640]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    rng = Random(14)
    groups = defaultdict(list)
    test,labels = [],[]
    counts,rejected = Counter(), Counter()
    seen = set()
    def collect(task,rows,n,held):
        flat = [p for d,q,opts,y in rows for p in candidates(d,q,opts)]
        raw = iter(encode(tok,flat))
        for d,q,opts,y in rows:
            x = [next(raw) for _ in opts]
            if counts[task]>=n:
                break
            if max(map(len,x))>=LIMIT or (d,q) in seen and task!='priority':
                rejected[task]+=1
                continue
            seen.add((d,q))
            ids = rng.sample(range(len(opts)),len(opts))
            a = np.full((len(ids),LIMIT),-1,dtype='<i4')
            for j,i in enumerate(ids):
                a[j,:len(x[i])] = x[i]
            if held:
                test.append(a)
                labels.append((task,len(ids),ids.index(y)))
            else:
                groups[len(ids)].append((a,ids.index(y)))
            counts[task]+=1

    novel_rows = list(novel(rng))
    for t in ('ring','two_hops'):
        collect(t,[r for name,r in novel_rows if t==name],96,True)
    sources = read('docs/RAY_TASKS.json')+read('docs/RAY_TRAIN.json')
    for s in sorted(sources,key=lambda s:s['config'] not in HELD):
        t = s['config'] if s['repo']=='tasksource/bigbench' else s['repo']
        if t in SKIP or t not in HELD and s['repo'] not in {
                'tasksource/bigbench','stanfordnlp/snli','allenai/ai2_arc','tau/commonsense_qa',
                'allenai/quartz','jinaai/negation-dataset','rajpurkar/squad_v2'}:
            continue
        rows = []
        for r in itertools.islice(stream(s),600):
            if len(r['options'])<=6:
                q = r['question']
                if t=='stanfordnlp/snli':
                    q = 'Relation to this hypothesis: '+q
                rows.append((r['context'],q,r['options'],r['index']))
        rng.shuffle(rows)
        collect(t,rows,80 if t in HELD else 72,t in HELD)
    collect('priority',list(policies(rng)),2304,False)
    assert all(counts[t]>0 for t in HELD)
    meta = {}
    blind = np.concatenate(test+list(archived()))
    order = np.random.default_rng(140).permutation(len(blind))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        def add(k,a,y=None):
            a = np.ascontiguousarray(a)
            meta[k] = dict(rows=len(a),tokens_sha256=sha256(a).hexdigest())
            z.writestr(k+'.bin',a.tobytes())
            if y is not None:
                meta[k]['labels_sha256'] = sha256(bytes(y)).hexdigest()
                z.writestr(k+'.y',bytes(y))
        add('blind',blind[order])
        for k,rows in groups.items():
            arrays,ys = zip(*rows)
            add(str(k),np.concatenate(arrays),ys)
        with ZipFile('runs/ray126/tokens.zip') as old:
            replay,ys = [],[]
            for t in TASKS:
                y = old.read(t+'.y')
                idx = rng.sample(range(len(y)),768)
                replay.append(np.frombuffer(old.read(t+'.bin'),'<i4').reshape(-1,LIMIT)[idx])
                ys.extend(y[i] for i in idx)
            add('1',np.concatenate(replay),ys)
        z.writestr('manifest.json',json.dumps(meta))
    local = json.dumps(dict(labels=labels,order=order.tolist()))
    (ROOT/'local.json').write_text(local)
    files = ['docs/RAY_TASKS.json','docs/RAY_TRAIN.json','checkpoints/ray-v12.6/supervised.safetensors',
             'checkpoints/ray-v12.5/jev.json','checkpoints/ray-v13/jev.json','runs/ray125/local.json',
             'runs/ray13/local.json','runs/ray14/local.json','experiments/ray14_data.py']
    audit = dict(counts=counts,rejected=rejected,held=sorted(set(t for t,k,y in labels)),manifest=meta,
                 frozen={f:sha256(Path(f).read_bytes()).hexdigest() for f in files})
    print(counts,rejected,meta['blind'])
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    pack()
