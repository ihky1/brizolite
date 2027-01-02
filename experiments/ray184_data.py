"""Balanced execution traces with line-level and transition supervision."""
from experiments.ray183_data import (Path, json, sha256, SEEDS, Random, POOL, groups, stories, panels as old,
    token_map, labeled, step, ZipFile, ZIP_DEFLATED, OUT as PRIOR)
from experiments.ray182_data import words, KINDS, OPS
from experiments.prism07_data import sample_action

ROOT = Path('runs/ray184')
OUT = PRIOR.parent/'ray-v18.4'
FAMILIES = ('indirect','conditional','rotation')
NEW = 'Anya Boris Cyrus Delia Enzo Faye Greta Hilda Ivo Jon Keira Lupe Mika Nell Otto Paco'.split()
CAL = 'Ari Bert Cora Drew Ezra Fern Greg Hope Inez Jules Kit Lucy'.split()


def phrase(names,act,rng,split):
    op,i,j = act
    kind,n = OPS[op]
    a,b = names[i],names[j]
    c = rng.choice([v for v in names if v not in (a,b)])
    bank = {
      'move':[f'{a} forwards {n} units to {b}',f'Upon request, {b} is granted {n} by {a}',
              f'{a} is ready and they give {n} to {b}',f'{b} obtains {n} from {a}',
              f'{a} hands over {n} to {b}',f'{b} gets a delivery of {n} courtesy of {a}'],
      'add':[f'{a} gains {n} units',f'An extra {n} reaches {a}',f'{a} opens a box and they gain {n}',
             f'Credit {a} with {n}',f'A bonus of {n} goes to {a}',f'An unexpected {n} arrives for {a}'],
      'remove':[f'{a} gives up {n} units',f'A loss of {n} hits {a}',f'{a} finds they are short by {n}',
                f'Charge {a} a fee of {n}',f'{a} spends {n}',f'{a} reports that they consumed {n}'],
      'swap':[f'{a} trades everything with {b}',f'{a} and {b} exchange all their stock',
              f'{b} meets {a} and they swap totals',f'Interchange the balances of {a} and {b}',
              f'{a} and {b} trade places',f'Between {a} and {b}, the entire inventories change hands'],
      'copy':[f'{b} adopts the count of {a}',f'Overwrite {b} using the value in {a}',
              f'{a} is the reference and {b} matches it',f'{b} mirrors {a}',
              f'Give {b} the same balance as {a}',f'The figure for {a} becomes the new count at {b}'],
      'gate':[f'Only if {a} leads {b}, send one from {a} to {b}',
              f'{b} gets one from {a} whenever {b} trails {a}',
              f'If {a} is ahead of {b}, they give one to {b}',f'When {b} has fewer, {a} gives one to {b}',
              f'{a} passes one to {b} provided {a} exceeds {b}',
              f'Unless {b} has at least as much as {a}, one goes to {b} from {a}']
    }
    text = bank[kind][rng.randrange(4) if split==0 else 3+split]
    if split==0 and rng.random()<.25:
        text = rng.choice([f'{c} waits while ',f'Ignoring {c}, '])+text
    if split==2 and kind=='move':
        text = f'{c} watches as '+text
    return text+'.'


def fixtures():
    rng = Random(184017)
    for family in FAMILIES:
        for _ in range(80):
            names = rng.sample(NEW,4)
            s = tuple(rng.sample(range(2,6),4))
            a,b,c,d = rng.sample(range(4),4)
            options = list(map(str,range(15)))
            rng.shuffle(options)
            for x,y in ((a,b),(b,a)):
                seq = {'indirect':[(0,x,y),(5,d,d),(6,d,d),(0,x,c)],
                       'conditional':[(10,x,y),(4,c,c),(6,d,d),(10,c,x)],
                       'rotation':[(8,x,y),(8,x,c),(8,c,d),(8,a,d)]}[family]
                lines = ['Snapshot: '+', '.join(f'{v}={n}' for v,n in zip(names,s))+'.']
                states = [s]
                for act in seq:
                    lines.append(phrase(names,act,rng,2))
                    states.append(step(states[-1],act))
                q = f'Taking {names[a]} together with {names[d]}, what is their total?'
                gold = options.index(str(states[-1][a]+states[-1][d]))
                yield ('choice','\n'.join(lines),q,options,gold),states,seq


def unseen():
    # A three-way cycle cannot be executed as one of the six supported primitives.
    for row,states,acts in list(fixtures())[320:]:
        names = words(row[1].splitlines()[0])[1::2]
        x,y,c = acts[0][1],acts[0][2],acts[1][2]
        line = f'Rotate the inventories from {names[x]} to {names[y]} to {names[c]} and back to {names[x]}.'
        opts = list(map(str,range(8)))
        yield ('choice',row[1].splitlines()[0]+'\n'+line,f'How many are at {names[x]}?',opts,states[2][x]),states[:3],acts[:2]


def panels():
    return dict(**old(),robust=list(fixtures()),unseen=list(unseen()))


def traces(split,count):
    rng = Random(184+split)
    for t in range(count):
        names = rng.sample(CAL if split else POOL,4)
        state = tuple(rng.sample(range(8),4))
        lines = [labeled('Record: '+', '.join(f'{a}={v}' for a,v in zip(names,state))+'.','init',names)]
        for j in range(4):
            kind = KINDS[1+(t+j)%6]
            op = rng.choice([i for i,(k,n) in enumerate(OPS) if k==kind])
            act = sample_action(rng,4,op)
            _,a,b = act
            line = phrase(names,act,rng,split)
            lines.append(labeled(line,kind,names,a,b if a!=b else None))
        a,b = rng.sample(range(4),2)
        query = rng.choice([f'What is the joint total of {names[a]} and {names[b]}?',
                            f'Count all items left at {names[a]} plus {names[b]}.'])
        lines.append(labeled(query,'sum',names,a,b))
        yield lines


def transition(line,names,state):
    """Enumerate possible roles and intents, keeping the surface magnitude fixed."""
    text,k,tags,a,b = line
    w = words(text)
    i = names.index(w[a])
    j = names.index(w[b]) if b>=0 else i
    n = next((int(v) for v in w if v.isdecimal()),1)
    target = step(state,(OPS.index((KINDS[k],n)),i,j))
    candidates = []
    for op,(kind,qty) in enumerate(OPS):
        if kind in ('move','add','remove') and (qty!=n or not any(v.isdecimal() for v in w)):
            continue
        for x,u in enumerate(names):
            for y,v in enumerate(names):
                unary = kind in ('add','remove')
                if u not in w or v not in w or unary!=(x==y):
                    continue
                candidates.append([KINDS.index(kind),w.index(u),-1 if unary else w.index(v),
                                   int(step(state,(op,x,y))==target)])
    assert any(r[3] for r in candidates)
    return target,candidates


def pack():
    from tokenizers import Tokenizer
    ids = {}
    def idx(t):
        return ids.setdefault(t,len(ids))
    labels,trans = [],[]
    def append(line,choices=None):
        text,k,tags,a,b = line
        labels.append([idx(text),k,tags,a,b])
        trans.append(choices or [])
    for story in traces(0,4096):
        w = words(story[0][0])
        names,state = w[1::2],tuple(map(int,w[2::2]))
        append(story[0])
        for line in story[1:-1]:
            state,candidates = transition(line,names,state)
            append(line,candidates)
        append(story[-1])
    for story in stories(6):
        for line in story:
            append(line)
    for stage in groups():
        for group in stage[:512]:
            for line in group:
                append(line)
    calibration = [[idx(t),k,a,b] for story in traces(1,512) for t,k,_,a,b in story]
    assert not {r[0] for r in labels}&{r[0] for r in calibration}
    stop = len(ids)
    data = panels()
    routes = {k:[[idx(t) for t in r[1].splitlines()+[r[2]]] for r,_,_ in panel] for k,panel in data.items()}
    assert min(i for panel in routes.values() for case in panel for i in case)>=stop
    raw = {'labels.json':labels,'transitions.json':trans,'calibration.json':calibration,
           'bench.json':routes['world'][:132:3]}
    for key,path in [('qwen','runs/ray17/base'),('ettin','.ettin')]:
        tok = Tokenizer.from_file(path+'/tokenizer.json')
        raw[key+'.json'] = [token_map(tok,t) for t in ids]
        assert max(len(y) for x,y in raw[key+'.json'])<=32
    audit = json.loads((PRIOR/'data.json').read_text())
    for k in ('stages','count'):
        audit.pop(k,None)
    audit.update(train_lines=stop,total_lines=len(ids),train_rows=len(labels),calibration_rows=len(calibration),
                 routed=sum(map(len,data.values())),test_sha256=sha256(json.dumps(data).encode()).hexdigest(),hashes={})
    OUT.mkdir(exist_ok=True,parents=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,obj in raw.items():
            b = json.dumps(obj).encode()
            audit['hashes'][name] = sha256(b).hexdigest()
            z.writestr(name,b)
    (ROOT/'routes.json').write_text(json.dumps(routes))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    (OUT/'models.json').write_bytes((PRIOR/'models.json').read_bytes())
    print(stop,len(ids),len(labels),audit['routed'])


if __name__=='__main__':
    pack()
