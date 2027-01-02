"""Generate paired traces and independent six-step interventions."""
from experiments.ray18_data import (OLD, ROOT as LAST, OUT as PRIOR, read, sha256, np, json, Random,
    pq, ZipFile, ZIP_DEFLATED, reorder, normalize, tokenizer, encode, choice, Path, evaluation as old_rows)
from experiments.prism07_data import step, POOL, FRESH, OPS, sample_action
from experiments.ray143_data import convert
from experiments.ray181_format import events

ROOT = Path('runs/ray181')
OUT = Path('checkpoints/ray-v18.1')
FAMILIES = ['badges','lockers_uk','sum','conditional','winogrande','wic']


def roll(s,actions):
    states = [s]
    for action in actions:
        states.append(step(states[-1],action))
    return states


def action_text(names,act,style):
    op,i,j = act
    kind,n = OPS[op]
    a,b = names[i],names[j]
    return {
        'move': [f'Move {n} from {a} to {b}',f'{b} receives {n} from {a}',f'{a} ships {n} units to {b}'],
        'add': [f'Add {n} to {a}',f'{a} gets {n} more',f'A shipment of {n} arrives at {a}'],
        'remove': [f'Remove {n} from {a}',f'{a} loses {n}',f'{a} discards {n} units'],
        'swap': [f'Swap {a} and {b}',f'{b} and {a} trade holdings',f'{a} exchanges its entire allocation with {b}'],
        'copy': [f'Copy the quantity of {a} to {b}',f'Set {b} equal to {a}',f'Replace the balance of {b} with that of {a}'],
        'gate': [f'If {a} has more than {b}, transfer one from {a} to {b}',
                 f'{b} gets one from {a} only if {b} has less than {a}',
                 f'Only when {a} exceeds {b}, {a} sends one unit to {b}']
    }[kind][style]+'.'


def distinct_action(rng,state,kinds):
    while True:
        action = sample_action(rng,4,rng.choice(kinds))
        if step(state,action)!=state:
            return action


def initial(names,s):
    return 'Starting holdings: '+', '.join(f'{a}={v}' for a,v in zip(names,s))+'.'


def training(n=4096):
    rng = Random(181)
    for i in range(n):
        names = rng.sample(POOL,4)
        unique = i%2==0
        start = tuple(rng.sample(range(8),4))
        actions = []
        for j in range(3):
            s = roll(start,actions)[-1]
            actions.append(distinct_action(rng,s,[8] if unique else list(range(11))))
        states = roll(start,actions)
        target = rng.randrange(4)
        if unique:
            item = start[target]
            opts = rng.sample(names,4)
            y = opts.index(names[states[-1].index(item)])
            qs = [f'Who now has value {item}?',f'Who holds the value originally assigned to {names[target]}?']
        else:
            opts = list(map(str,range(8)))
            y = states[-1][target]
            qs = [f'What is the final amount at {names[target]}?',f'How many units does {names[target]} have now?']
        for view in range(2):
            text = '\n'.join([initial(names,start)]+[action_text(names,a,view) for a in actions])
            yield choice(text,qs[view],opts,y),states,actions


def triples():
    rng = Random(1819)
    for task in FAMILIES[:4]:
        for _ in range(60):
            names = rng.sample(FRESH,4)
            start = tuple(rng.sample(range(8),4))
            actions = []
            perm = task in ('badges','lockers_uk')
            for j in range(5):
                s = roll(start,actions)[-1]
                if perm:
                    a = distinct_action(rng,s,[8])
                elif task=='conditional' and j%2==0:
                    a = sample_action(rng,4,10)
                else:
                    a = distinct_action(rng,s,[0,4,5,6,7,8,9])
                actions.append(a)
            s = roll(start,actions)[-1]
            i,j,k,l = rng.sample(range(4),4)
            if perm:
                opts = rng.sample(names,4)
                item = s[i]
                owner = names[start.index(item)]
                ends = [(8,i,j),(8,i,k)]
                gold = [opts.index(names[v]) for v in (j,k)]
                qs = [f'Which site has badge {item} now?',f'Where did the badge initially at {owner} end up?']
                if task=='lockers_uk':
                    qs = [f'Де тепер жетон номер {item}?',f'Де зараз жетон, який на початку був у {owner}?']
            else:
                ends = [(4,i,i),(6,i,i)] if 0<s[i]<7 else [(4,i,i),(5,i,i)] if s[i]==0 else [(6,i,i),(7,i,i)]
                if task=='sum':
                    qs = [f'How many units remain at {names[i]} and {names[j]} combined?',
                          f'Add the final balances of {names[j]} and {names[i]}. What is the total?']
                    values = [step(s,a)[i]+s[j] for a in ends]
                else:
                    qs = [f'What balance remains at {names[i]}?', f'After all six updates how many units are in {names[i]}?']
                    values = [step(s,a)[i] for a in ends]
                opts = rng.sample(values+rng.sample([v for v in range(15 if task=='sum' else 8) if v not in values],2),4)
                gold = [opts.index(v) for v in values]
                opts = list(map(str,opts))
            for variant,view in ((0,0),(0,1),(1,0)):
                acts = actions+[ends[variant]]
                if task=='lockers_uk':
                    lines = ['Початкові номери жетонів: '+', '.join(f'{a}={v}' for a,v in zip(names,start))+'.']
                    lines += [f'{names[a]} і {names[b]} обмінялися жетонами.' for op,a,b in acts]
                else:
                    lines = [initial(names,start).replace('holdings','badge numbers' if perm else 'warehouse counts')]
                    lines += [action_text(names,a,2) for a in acts]
                yield choice('\n'.join(lines),qs[view],opts,gold[variant]),roll(start,acts),acts


def external():
    rng = Random(1818)
    seen = {normalize(r[1]) for v in ('143','161') for r in read('runs/ray'+v+'/external.json')}
    for task in FAMILIES[4:]:
        data = pq.read_table('runs/ray143/'+task+'.parquet').to_pylist()
        rng.shuffle(data)
        count = 0
        for row in data:
            d,q,o,y = convert(task,row)
            if normalize(d) in seen or y not in (0,1) or len(set(o))!=2:
                continue
            seen.add(normalize(d))
            yield choice(*reorder(rng,d,q,o,y))
            count += 1
            if count==120:
                break
        assert count==120


def evaluation():
    return old_rows()+[r for r,_,_ in triples()]+list(external())


def pack():
    tok = tokenizer(OLD/'base')
    traces = list(training())
    test = evaluation()
    assert len({(r[1],r[2]) for r in test[2600:]})==960
    assert sha256(json.dumps(test[:2600]).encode()).hexdigest()==read(PRIOR/'data.json')['test_sha256']
    with ZipFile(LAST/'tokens.zip') as archive:
        def checked(key):
            data = archive.read(key)
            assert sha256(data).hexdigest()==read(PRIOR/'data.json')['hashes'][key]
            return data
        old = json.loads(checked('meta.json'))
        pre = np.split(np.frombuffer(checked('once.bin'),'<i4'),np.cumsum(old['once'])[:-1])
        previous = np.split(np.frombuffer(checked('twice.bin'),'<i4'),np.cumsum(old['twice'])[:-1])
        cal = json.loads(checked('cal.json'))
    n = len(traces)
    replay = Random(181).sample(range(old['splits'][0]),2048)
    selected = replay+list(range(16384,16896))
    rows = [r for r,_,_ in traces]
    ids = [encode(tok,*r[:-1],twice=True) for r in rows]
    assert all(len(events(x))==4 for x in ids)
    ids += [pre[i].tolist() for i in replay]+cal+[x.tolist() for x in previous]
    ids += [encode(tok,*r[:-1],twice=True) for r in test[2600:]]
    assert all(len(events(x))==7 for x in ids[-960:-240])
    digests = [sha256(np.array(x,dtype='<i4').tobytes()).digest() for x in ids]
    assert not set(digests[:n+2048])&set(digests[n+2048:])
    assert not set(digests[n+2048:n+2560])&set(digests[n+2560:])
    meta = dict(splits=[n,len(replay),len(cal),len(test)],letters=old['letters'],lengths=list(map(len,ids)),
        widths=[len(r[3]) for r in rows]+[old['widths'][i] for i in selected]+old['widths'][16896:]+[len(r[3]) for r in test[2600:]],
        types=[0]*n+[old['types'][i] for i in selected]+old['types'][16896:]+[0]*960,
        labels=[r[-1] for r in rows]+[old['labels'][i] for i in selected],
        states=[s for _,s,_ in traces],actions=[a for _,_,a in traces])
    assert len(meta['types'])==len(meta['widths'])==len(ids)
    raw = {'ids.bin':np.concatenate(ids).astype('<i4').tobytes(),'meta.json':json.dumps(meta).encode()}
    src = read('checkpoints/ray-v14.3/data.json')['sources']
    for k in FAMILIES[4:]:
        assert sha256(Path('runs/ray143/'+k+'.parquet').read_bytes()).hexdigest()==src[k][-1]
    audit = dict(splits=meta['splits'],sources={k:src[k] for k in FAMILIES[4:]},families=FAMILIES,
        prism=read('checkpoints/prism-v0.11/training.json')['sha256'],parent=read(PRIOR/'checksums.json'),
        test_sha256=sha256(json.dumps(test).encode()).hexdigest(),hashes={k:sha256(v).hexdigest() for k,v in raw.items()})
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    (OUT/'models.json').write_bytes((PRIOR/'models.json').read_bytes())
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)
    print(meta['splits'],max(meta['lengths']),sum(meta['lengths']))


if __name__=='__main__':
    pack()
