"""Line-level supervision with increasingly long training trajectories."""
from pathlib import Path
from random import Random
import json
import re
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from experiments.prism07_data import OPS, POOL, sample_action, step

OUT = Path('checkpoints/ray-v18.2')
ROOT = Path('runs/ray182')
PARENT = OUT.parent/'ray-v18.1'
WORDS = re.compile(r'[^\W\d_]+|\d+')
KINDS = ('init','move','add','remove','swap','copy','gate','lookup','owner','original','sum')
SEEDS = (17,29,43)


def words(line):
    return [m.group() for m in WORDS.finditer(line)]


def token_map(tok,line):
    e = tok.encode(line)
    matches = list(WORDS.finditer(line))
    indices = [next(i for i,(l,r) in enumerate(e.offsets) if l<=m.end()-1<r) for m in matches]
    return e.ids,indices


def labeled(text,kind,names,a=None,b=None):
    tokens = words(text)
    tags = [0]*len(tokens)
    for i,w in enumerate(tokens):
        if w.isdecimal():
            tags[i] = 2
        elif w in names:
            tags[i] = 1
    ptr = [tokens.index(names[t]) if t is not None else -100 for t in (a,b)]
    return [text,KINDS.index(kind),tags,*ptr]


def stories(length,count=1024):
    rng = Random(18200+length)
    for _ in range(count):
        names = rng.sample(POOL,4)
        values = tuple(rng.randrange(8) for _ in names)
        prefix = rng.choice(['Balances','Inventory','Відомість','Initial values','Points','Tokens','Ledger'])
        fmt = rng.choice(['{}={}','{} has {}','{}: {}','{} — {}'])
        header = prefix+': '+', '.join(fmt.format(k,v) for k,v in zip(names,values))+'.'
        lines = [labeled(header,'init',names)]
        if length==0:
            yield lines
            continue
        for j in range(length):
            op,i,k = sample_action(rng,4)
            kind,n = OPS[op]
            a,b = names[i],names[k]
            phrase = rng.choice({
                'move':[f'Send {n} from {a} to {b}',f'{a} transfers {n} to {b}',f'{b} receives {n} from {a}',
                        f'Give {b} {n} from {a}',f'{n} go to {b} from {a}',f'{b} is given {n} by {a}',
                        f'Переказати {n} від {a} до {b}'],
                'add':[f'Add {n} to {a}',f'{a} earns {n}',f'Increase {a} by {n}',f'{a} receives {n} extra',f'Deliver {n} items to {a}'],
                'remove':[f'Subtract {n} from {a}',f'{a} uses {n}',f'Decrease {a} by {n}',f'{a} loses {n} units',f'Deduct {n} from {a}'],
                'swap':[f'{a} and {b} trade their items',f'Swap {a} with {b}',f'Exchange counts at {a} and {b}',
                        f'{a} та {b} помінялися місцями',f'Обміняти вміст {a} і {b}'],
                'copy':[f'Copy {a} into {b}',f'{b} takes the value of {a}',f'Make {b} match {a}',f'Duplicate {a} at {b}'],
                'gate':[f'If {a} holds more than {b}, transfer one to {b} from {a}',
                        f'Move one from {a} to {b} only if {a} has more',
                        f'When {b} has less than {a}, send one from {a} to {b}']
            }[kind])
            if rng.random()<.2:
                other = rng.choice([x for x in names if x not in (a,b)])
                phrase += f' and leave {other} untouched'
            lines.append(labeled(phrase+'.',kind,names,i,k if k!=i else None))
            values = step(values,(op,i,k))
        i,j = rng.sample(range(4),2)
        a,b = names[i],names[j]
        kind = rng.choice(KINDS[7:])
        n = values[i]
        q = rng.choice({
            'lookup':[f'How many are at {a}?',f'What is the remaining total for {a}?',f'Give the latest count for {a}.'],
            'owner':[f'Who holds item {n}?',f'Which person currently has {n}?',f'Де знаходиться предмет {n}?'],
            'original':[f'Who ended up with the item that started at {a}?',f'Locate the original property of {a}.',
                        f'У кого річ, що спершу належала {a}?'],
            'sum':[f'What is the sum for {a} plus {b}?',f'Count {a} and {b} together.',f'Combine the quantities at {a} and {b}.']
        }[kind])
        lines.append(labeled(q,kind,names,i if kind!='owner' else None,j if kind=='sum' else None))
        yield lines


def challenge():
    """Only for evaluation. Same transaction in two voices and both directions."""
    rng = Random(7812)
    for _ in range(120):
        names = rng.sample('Jude Alex Tara Esme Anil Cleo Sven Lou Hana Elsa Pete Lars Erin Lara Paul Noel'.split(),4)
        start = tuple(rng.sample(range(2,6),4))
        amount = rng.randint(1,2)
        label = ', '.join(f'{name} has {v}' for name,v in zip(names,start))
        opts = list(map(str,range(8)))
        rng.shuffle(opts)
        for i,j in [(0,1),(1,0)]:
            a,b = names[i],names[j]
            act = (amount-1,i,j)
            final = step(start,act)
            noun = 'credit' if amount==1 else 'credits'
            for line in (f'{a} will pay {amount} {noun} to {b}.',f'{b} will be paid {amount} {noun} by {a}.'):
                yield ('choice','Credits: '+label+'.\n'+line,f'How many credits does {names[0]} have left?',opts,opts.index(str(final[0]))),[start,final],[act]


def eligible(row):
    # A narrow contract. Free-form requests stay on the original Ray path.
    kind,state,q,options,_ = row
    if kind!='choice' or not isinstance(state,str) or not isinstance(q,str):
        return False
    lines = state.splitlines()
    return (2<=len(lines)<=13 and len(re.findall(r'\b[0-7]\b',lines[0]))==4 and
            all(0<len(words(t))<=32 for t in lines+[q]))


def pack():
    from experiments.ray181_data import evaluation
    from tokenizers import Tokenizer
    old = evaluation()
    prior = json.loads((PARENT/'data.json').read_text())
    assert sha256(json.dumps(old).encode()).hexdigest()==prior['test_sha256']
    extra = [x[0] for x in challenge()]
    rows = old+extra
    text,lookup = [],{}
    def index(t):
        if t not in lookup:
            lookup[t] = len(text)
            text.append(t)
        return lookup[t]
    stages = []
    for length in (0,1,2,4,6):
        group = []
        for story in stories(length):
            group.append([[index(line),*labels] for line,*labels in story])
        stages.append(group)
    stop = len(text)
    routes = {str(i):[index(t) for t in r[1].splitlines()+[r[2]]] for i,r in enumerate(rows) if eligible(r)}
    assert all(idx>=stop for idx in set(sum(routes.values(),[]))), 'test line repeated in training'
    print('routed',len(routes),'lines',len(text),'train',stop,flush=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    raw = {'labels.json':json.dumps(stages).encode(),
           'bench.json':json.dumps([routes[str(2600+3*i)] for i in range(44)]).encode()}
    for key,path in [('qwen','runs/ray17/base'),('ettin','.ettin')]:
        tok = Tokenizer.from_file(path+'/tokenizer.json')
        ids = [token_map(tok,t) for t in text]
        print(key,max(len(x) for x,_ in ids),max(len(y) for _,y in ids),flush=True)
        raw[key+'.json'] = json.dumps(ids).encode()
    models = json.loads((PARENT/'models.json').read_text())
    models['ettin'] = dict(repo='jhu-clsp/ettin-encoder-17m',revision='987607455c61e7a5bbc85f7758e0512ea6d0ae4c',
        license='MIT',files={p.name:sha256(p.read_bytes()).hexdigest() for p in Path('.ettin').glob('*') if p.is_file()})
    audit = dict(stages=[0,1,2,4,6],count=1024,seeds=SEEDS,train_lines=stop,total_lines=len(text),
                 test_sha256=sha256(json.dumps(rows).encode()).hexdigest(),routed=len(routes),
                 parent=prior['parent'],prism=prior['prism'],hashes={k:sha256(v).hexdigest() for k,v in raw.items()})
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    (OUT/'models.json').write_text(json.dumps(models,indent=2))
    (ROOT/'routes.json').write_text(json.dumps(dict(routes=routes,text=text)))
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for name,value in raw.items():
            z.writestr(name,value)


if __name__=='__main__':
    pack()
