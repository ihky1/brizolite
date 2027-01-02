"""Role-preserving paraphrases, reversed transactions and held-out transfer domains."""
from experiments.ray182_data import (POOL, Random, labeled, stories, challenge, step, json,
    Path, sha256, token_map, ZipFile, ZIP_DEFLATED, SEEDS, OUT as PRIOR)

OUT = PRIOR.parent/'ray-v18.3'
ROOT = Path('runs/ray183')
DOMAINS = ('energy','publishing','sports')


def groups():
    rng = Random(183)
    for task in ('move','gate','sum','move'):
        stage = []
        for _ in range(1024):
            names = rng.sample(POOL,4)
            i,j = rng.sample(range(4),2)
            n = rng.randint(1,4)
            verb,past = rng.choice([('give','given'),('send','sent'),('forward','forwarded'),
                                    ('hand','handed'),('transfer','transferred'),('pass','passed')])
            group = []
            for x,y in [(i,j),(j,i)]:
                a,b = names[x],names[y]
                pair = {
                    'move':(f'{a} will {verb} {n} tokens to {b}.',f'{b} will be {past} {n} tokens by {a}.'),
                    'gate':(f'Provided {a} has more than {b}, {a} can send one to {b}.',
                            f'{b} gets one from {a} if {b} holds less than {a}.'),
                    'sum':(f'How many items do {a} and {b} have in total?',
                           f'Find the combined amount held by {a} plus {b}.')
                }[task]
                group.extend(labeled(t,task,names,x,y) for t in pair)
            stage.append(group)
        yield stage


def fresh():
    rng = Random(777183)
    for domain,verb,past,unit in zip(DOMAINS,['divert','license','donate'],
            ['diverted','licensed','donated'],['watts','rights','points']):
        for _ in range(60):
            names = rng.sample('Arlo Basil Cairo Dara Edda Felix Gio Hazel Ivan Jade Kira Lyle Milo Nia Orla Petra'.split(),4)
            s = tuple(rng.sample(range(2,6),4))
            n = 2
            opts = list(map(str,range(15)))
            rng.shuffle(opts)
            prefix = domain+': '+', '.join(f'{a}={v}' for a,v in zip(names,s))+'.'
            i,j,k,_ = rng.sample(range(4),4)
            q = f'What do {names[i]} and {names[k]} hold altogether?'
            for x,y in [(i,j),(j,i)]:
                a,b = names[x],names[y]
                act = (n-1,x,y)
                end = step(s,act)
                for line in (f'{a} plans to {verb} {n} {unit} to {b}.',
                             f'{n} {unit} are {past} to {b} by {a}.'):
                    yield ('choice',prefix+'\n'+line,q,opts,opts.index(str(end[i]+end[k]))),[s,end],[act]


def panels():
    from experiments.ray181_data import triples
    return dict(world=list(triples()),payment=list(challenge()),fresh=list(fresh()))


def pack():
    from tokenizers import Tokenizer
    data = panels()
    ids = {}
    def idx(t):
        return ids.setdefault(t,len(ids))
    stages = [list(stories(n)) for n in (0,1,2,4,6)]+list(groups())
    # End with replay to avoid erasing unary operations and lookup queries.
    stages.append(list(stories(4)))
    labels = [[[[idx(t),*l] for t,*l in story] for story in stage] for stage in stages]
    stop = len(ids)
    routes = {k:[[idx(t) for t in r[1].splitlines()+[r[2]]] for r,_,_ in panel] for k,panel in data.items()}
    assert min(i for panel in routes.values() for case in panel for i in case)>=stop
    raw = {'labels.json':labels,'bench.json':routes['world'][:132:3]}
    for key,path in [('qwen','runs/ray17/base'),('ettin','.ettin')]:
        tok = Tokenizer.from_file(path+'/tokenizer.json')
        raw[key+'.json'] = [token_map(tok,t) for t in ids]
        assert max(len(y) for x,y in raw[key+'.json'])<=32
    audit = json.loads((PRIOR/'data.json').read_text())
    audit.update(stages=[0,1,2,4,6,'move','gate','sum','move',4],train_lines=stop,total_lines=len(ids),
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
    print(stop,len(ids),audit['routed'])


if __name__=='__main__':
    pack()
