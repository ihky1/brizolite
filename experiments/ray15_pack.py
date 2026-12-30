"""Build the train/calibration partition before tokenization and teacher scoring."""
from collections import defaultdict
from experiments.ray15_data import ROOT,OUT,read,sha256,Random,json,np,ZipFile,ZIP_DEFLATED,Counter,reorder,BASE
from experiments.ray96_stream import stream
from experiments.ray15_format import direct,compatibility

QUOTAS = {'stanfordnlp/snli':92000,'rajpurkar/squad_v2':48000,
          'google-research-datasets/go_emotions':22000,'PolyAI/banking77':9500,
          'jinaai/negation-dataset':9600,'google/boolq':9100,'allenai/ai2_arc':1100,
          'allenai/quartz':2550,'allenai/qasc':7800,'tau/commonsense_qa':9400}


def corpus(exclude):
    rng = Random(150)
    groups = defaultdict(list)
    for src in read('docs/RAY_TRAIN.json')+read('docs/RAY_TASKS.json'):
        repo = src['repo']
        name = src['config'] if repo=='tasksource/bigbench' else repo
        if repo not in QUOTAS and repo!='tasksource/bigbench':
            continue
        if name in {'tracking_shuffled_objects','navigate','ruin_names','snarks','date_understanding','logical_deduction'}:
            continue
        for r in stream(src):
            d,q,opts,y = r['context'].strip(),r['question'].strip(),r['options'],r['index']
            if (d or q).casefold() in exclude or len(d)+len(q)>730:
                continue
            if len(opts)>5:
                if repo=='tasksource/bigbench':
                    continue
                opts = [opts[y]]+rng.sample([v for j,v in enumerate(opts) if j!=y],3)
                y = 0
            if sum(map(len,opts))>400:
                continue
            if repo=='stanfordnlp/snli':
                q = f'How is this claim related to the text? "{q}"'
            if repo=='PolyAI/banking77':
                q = 'What does this customer need help with?'
                opts = [o.replace('_',' ') for o in opts]
            key = sha256(json.dumps([d,q,sorted(opts)]).encode()).digest()
            if key in exclude:
                continue
            exclude.add(key)
            groups[name].append(reorder(rng,d,q,opts,y))
            if len(groups[name])>=QUOTAS.get(repo,1000):
                break
        if len(groups[name]):
            print(name,len(groups[name]),flush=True)
    return groups


def split(groups):
    rng = Random(17)
    train,cal = [],[]
    for name,pool in groups.items():
        rng.shuffle(pool)
        for d,q,opts,y in pool:
            # Keep repeated contexts on the same side of the calibration split.
            h = int.from_bytes(sha256((d or q).casefold().encode()).digest()[:4],'big')
            (cal if h%40==0 else train).append((name,d,q,opts,y))
    rng.shuffle(train)
    rng.shuffle(cal)
    return train,cal


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    panels = [read(ROOT/'external.json')]+[read(f'runs/ray{i}/external.json') for i in (145,144,143,142,141)]
    test = sum(panels,[])
    exclude = {(d or q).strip().casefold() for t,d,q,opts,y in test}
    groups = corpus(exclude)
    train,cal = split(groups)
    print('pool sizes',len(train),len(cal),flush=True)
    del groups
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
            add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    def enc(rows):
        return tok([pre+r+post for r in rows],add_special_tokens=False,return_attention_mask=False).input_ids
    paths = {k:ROOT/(k+'.bin') for k in ('direct','compat')}
    handles = {k:f.open('wb') for k,f in paths.items()}
    lengths = defaultdict(list)
    widths,labels,names,teach,classes = [],[],[],[],[]
    splits = []
    rng = Random(150)
    for split_name,rows,limit in [('train',train,200000),('cal',cal,4096),('test',test,len(test))]:
        n = 0
        for i in range(0,len(rows),1024):
            chunk = rows[i:i+1024]
            full = enc([direct(d,q,opts) for _,d,q,opts,y in chunk])
            singles = iter(enc([compatibility(d,q,o) for _,d,q,opts,y in chunk for o in opts]))
            for row,seq in zip(chunk,full):
                name,d,q,opts,y = row
                candidates = [next(singles) for _ in opts]
                if max(map(len,[seq]+candidates))>(256 if split_name=='test' else 192):
                    if split_name=='test':
                        raise ValueError(name)
                    continue
                for k,arrays in [('direct',[seq]),('compat',candidates)]:
                    lengths[k].extend(map(len,arrays))
                    handles[k].write(np.asarray(sum(arrays,[]),dtype='<i4').tobytes())
                widths.append(len(opts))
                if split_name!='test':
                    labels.append(y)
                    names.append(name)
                    if split_name=='train':
                        classes.append((name,opts[y]) if name in ('stanfordnlp/snli','google-research-datasets/go_emotions','PolyAI/banking77','google/boolq','rajpurkar/squad_v2') else None)
                if split_name=='train' and n<16384:
                    teach.append((d,q,opts))
                n+=1
                if n==limit:
                    break
            if i%32768==0:
                print(split_name,i,n,flush=True)
            if n==limit:
                break
        splits.append(n)
    for f in handles.values():
        f.close()
    print('final',splits,len(lengths['compat']),flush=True)
    assert splits==[200000,4096,len(test)]
    # Balance hard labels within repeated semantic tasks and cap rare-class influence.
    freq = Counter(classes)
    normal = Counter()
    count = Counter()
    for c,n in freq.items():
        if c:
            normal[c[0]]+=n**.5
            count[c[0]]+=n
    weights = [min(4.,count[c[0]]/normal[c[0]]/freq[c]**.5) if c else 1. for c in classes]
    ids = [tok.encode(c,add_special_tokens=False) for c in ['A','B','C','D','E','F','Yes','No']]
    assert all(len(t)==1 for t in ids)
    info = dict(weights=weights,widths=widths,labels=labels,lengths=lengths,splits=splits,ids=[i[0] for i in ids])
    raw = {'meta.json':json.dumps(info).encode(),'teach.json':json.dumps(teach).encode()}
    audit = dict(splits=splits,train=Counter(names[:splits[0]]),cal=Counter(names[splits[0]:]),
                 sequences={k:len(v) for k,v in lengths.items()})
    hashes = {k:sha256(v).hexdigest() for k,v in raw.items()}
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for k,f in paths.items():
            hashes[f.name]=sha256(f.read_bytes()).hexdigest()
            z.write(f,f.name)
        for k,v in raw.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(hashes))
    (OUT/'data.json').write_text(json.dumps(dict(**audit,hashes=hashes),indent=2))


if __name__=='__main__':
    pack()
