"""Dense multi-task training and local-only held-out labels."""
from experiments.ray171_data import (OLD, PRIOR, read, sha256, np, json, Random, pq, ZipFile, ZIP_DEFLATED,
    convert, reorder, normalize, render, tokenizer, encode, TYPES, mosaic, choice, Path, ROOT as LAST, OUT as LAST_OUT)

ROOT = Path('runs/ray18')
OUT = Path('checkpoints/ray-v18')
HARD = ['custody','windows','override_uk','stock','rte','swag']


def scenarios():
    rng = Random(1807)
    for task in HARD[:4]:
        for j in range(60):
            a,b,c,d,e = rng.sample('Maya Tom Finn Noor Beth Jules Kai Ava Ben Neil Amir Sofi Zoe Leo'.split(),5)
            if task=='custody':
                first = f'{a} and {b} start with the green and red keys respectively. They swap keys. {a} lends their key to {c}. '
                end = f' {c} hands the red key to {e}.'
                states = [first+f'{b} gives the green key to {v}.'+end for v in (a,d)]
                q = ['Who holds the green key last?', 'At the end, who has the key that was originally with '+a+'?']
                options = [a,d,c,e]
            elif task=='windows':
                h,m = rng.randint(8,18),rng.randint(10,32)
                wait = rng.randint(3,8)
                times = [f'{h}:{m+x:02}' for x in (-5,0,6,12)]
                states = [f'Trains depart at {", ".join(times)}. {e} arrives at {h}:{m-wait+v:02}. '
                          f'Walking to the platform takes {wait} minutes. Boarding closes one minute before departure.'
                          for v in (-2,1)]
                q = ['Which train is the first still available?', 'Select the earliest departure whose boarding deadline can be met.']
                options = [times[1],times[2],times[0],times[3]]
            elif task=='override_uk':
                actions = rng.sample(['Повернення коштів','Кредит магазину','Обмін','Безкоштовний ремонт'],4)
                default,exception,earlier,other = actions
                condition = ['заводський брак','помилку складу','пошкодження в дорозі'][j%3]
                states = [f'Звернення {j+1}. Клієнт спершу обрав «{earlier}», але відкликав заявку. '
                          f'За новою заявкою для відкритої упаковки діє «{default}». Якщо підтверджено {condition}, '
                          f'натомість застосовуємо «{exception}». Для запакованого товару діє «{other}». '
                          f'Упаковка відкрита. Перевірка {neg}підтвердила {condition}.' for neg in ('','не ')]
                q = ['Що запропонувати за правилами?', 'Як опрацювати останній чинний запит з урахуванням винятків?']
                options = [exception,default,earlier,other]
            else:
                x,y,z = rng.randint(35,90),rng.randint(6,15),rng.randint(2,5)
                states = [f'Depot {d} has {x} spare units. {y} ship to {a}. {b} sends {v} back to {d}. '
                          f'{a} discards two of its own units. One of the units at {d} then breaks.'
                          for v in (z,z+1)]
                options = list(map(str,[x-y+z-1,x-y+z,x-y,x-y+z+1]))
                q = [f'How many usable units remain at {d}?', f'Count working stock at depot {d} alone after all updates.']
            first,second = options[:2]
            rng.shuffle(options)
            for i,j,answer in ((0,0,first),(0,1,first),(1,0,second)):
                yield choice(states[i],q[j],options,options.index(answer))


def evaluation():
    old = read('runs/ray162/external.json')
    rows = mosaic()+[choice(d,q,o,y) for _,d,q,o,y in old]
    assert sha256(json.dumps(rows).encode()).hexdigest()==read(PRIOR/'data.json')['test_sha256']
    rows.extend(scenarios())
    seen = {normalize(render(r[1])) for r in rows}
    rng = Random(1818)
    for task in HARD[4:]:
        data = pq.read_table('runs/ray162/'+task+'.parquet').to_pylist()
        rng.shuffle(data)
        n = 0
        for row in data:
            d,q,o,y = convert(task,row)
            if normalize(d) in seen or len(d)+len(q)+sum(map(len,o))>1550 or len(set(o))!=len(o):
                continue
            seen.add(normalize(d))
            rows.append(choice(*reorder(rng,d,q,o,y)))
            n += 1
            if n==120:
                break
        assert n==120
    assert len({(r[1],r[2]) for r in rows[1640:]})==960
    return rows


def records(rng):
    # Every row is a separate state. The compact prompt shares the policy across 20 rows.
    domain,attr = rng.choice([('parcel','weight'),('invoice','amount'),('sensor','reading'),
                             ('booking','duration'),('machine','load'),('batch','size')])
    codes = rng.sample('red blue green gold pink white gray cyan black lime'.split(),4)
    threshold = rng.randint(20,80)
    limit = rng.choice(['at least','at most'])
    header = (f'For each {domain} return its lane, eligibility and rank. Lanes: '+
              ', '.join(f'{v}={chr(65+i)}' for i,v in enumerate(codes))+
              f'. Eligible A=yes B=no when {attr} is {limit} {threshold}. Rank A to E is last digit modulo 5 starting at A.\n')
    body,labels = [],[]
    for code,x in rng.sample([(c,v) for c in codes for v in range(10,100)],20):
        ok = x>=threshold if limit=='at least' else x<=threshold
        body.append(f'{code} {x}:')
        labels.append([codes.index(code),int(not ok),x%5])
    return header,body,labels


def pack():
    tok = tokenizer(OLD/'base')
    test = evaluation()
    prior = read(LAST_OUT/'data.json')
    with ZipFile(LAST/'tokens.zip') as archive:
        raw = {name:archive.read(name) for name in ('once.bin','twice.bin','meta.json')}
    for name,value in raw.items():
        assert sha256(value).hexdigest()==prior['hashes'][name]
    info = json.loads(raw['meta.json'])
    n,c,_ = info['splits']
    count = n+c
    lengths = info['once'][:count]
    offsets = np.cumsum([0]+info['twice'][:count])
    twice = np.frombuffer(raw['twice.bin'],dtype='<i4')
    raw['cal.json'] = json.dumps([twice[offsets[i]:offsets[i+1]].tolist() for i in range(n,count)]).encode()
    pre = np.frombuffer(raw['once.bin'],dtype='<i4')[:sum(info['once'][:count])]
    hashes = [sha256(row.tobytes()).digest() for row in np.split(pre,np.cumsum(info['once'][:count])[:-1])]
    info = {**{k:info[k] for k in ('letters','labels')},'splits':[n,c,len(test)],
            'types':info['types'][:count]+[TYPES.index(r[0]) for r in test],
            'widths':info['widths'][:count]+[len(r[3]) for r in test]}
    for view in ('once','twice'):
        ids = [encode(tok,*r[:-1],twice=view=='twice') for r in test]
        if view=='once':
            assert not set(hashes)&{sha256(np.array(v,dtype='<i4').tobytes()).digest() for v in ids}
            info[view] = lengths+list(map(len,ids))
            raw['once.bin'] = pre.tobytes()+np.concatenate(ids).astype('<i4').tobytes()
        else:
            info[view] = list(map(len,ids))
            raw['twice.bin'] = np.concatenate(ids).astype('<i4').tobytes()
    rng = Random(18)
    blocks = []
    for _ in range(4096):
        header,body,labels = records(rng)
        ids = tok.encode(header,add_special_tokens=False)
        positions = []
        for line in body:
            ids.extend(tok.encode(line,add_special_tokens=False))
            positions.append(len(ids)-1)
            ids.extend(tok.encode('\n',add_special_tokens=False))
        blocks.append([ids,positions,labels])
    assert len({tuple(b[0]) for b in blocks})==len(blocks)
    raw['blocks.json'] = json.dumps(blocks).encode()
    raw['meta.json'] = json.dumps(info).encode()
    src = {}
    for key in HARD[4:]:
        path = Path('runs/ray162')/(key+'.parquet')
        src[key] = dict(**read(path.with_suffix('.source.json')),sha256=sha256(path.read_bytes()).hexdigest())
    audit = dict(splits=info['splits'],dense=[4096,20,3],sources=src,prior=prior['hashes'],
                 test_sha256=sha256(json.dumps(test).encode()).hexdigest(),
                 hashes={k:sha256(v).hexdigest() for k,v in raw.items()})
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    (OUT/'models.json').write_bytes((PRIOR/'models.json').read_bytes())
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)
    print(info['splits'],max(info['once']),max(info['twice']),max(len(b[0]) for b in blocks))


if __name__=='__main__':
    pack()
