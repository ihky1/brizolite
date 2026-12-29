"""Composed eligibility rules, independent of all three-variable tables."""
from itertools import permutations, product
from random import Random
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import json
import numpy as np
from experiments.ray12_data import BASE,LIMIT,encode

ROOT = Path('runs/ray124')
OUT = Path('checkpoints/ray-v12.4')
STATES = list(product((0,1),repeat=4))
ACTIONS = (8,4,2,1)
OPS = [('both',lambda a,b:a&b),('at least one of',lambda a,b:a|b),
       ('exactly one of',lambda a,b:a^b),('neither',lambda a,b:1-(a|b)),
       ('not both',lambda a,b:1-(a&b)),('only the first of',lambda a,b:a&(1-b))]
TRAIN = [('warehouse','dispatch','invoice permit seal label inspection receipt signature license'.split()),
         ('library','renewal','card voucher deposit key stamp pass form badge'.split()),
         ('college','admission','essay diploma transcript reference waiver portfolio interview certificate'.split())]
TEST = [('harbor','departure','manifest clearance anchor radio'.split()),
        ('festival','entry','wristband ticket invitation ID'.split()),
        ('clinic','registration','referral consent appointment insurance'.split()),
        ('airport','boarding','passport visa reservation authorization'.split())]


def canonical(t):
    return min(tuple(t[STATES.index(tuple(v[i] for i in p))] for v in STATES)
               for p in permutations(range(4)))


@lru_cache(None)
def rules():
    found = {}
    for i,j,k in product(range(len(OPS)),repeat=3):
        f,g,h = [OPS[n][1] for n in (i,j,k)]
        table = tuple(h(f(a,b),g(c,d)) for a,b,c,d in STATES)
        found.setdefault(canonical(table),(table,(i,j,k)))
    result = list(found.values())
    Random(124).shuffle(result)
    return result


def clause(op,x,y):
    if op==5:
        return f'{x} is present and {y} is absent'
    if op==3:
        return f'{x} and {y} are both absent'
    if op==4:
        return f'at least one of {x} and {y} is absent'
    return f'{OPS[op][0]} {x} and {y} '+('are present' if op==0 else 'is present')


def trajectories(test=False):
    rng = Random(991 if test else 17)
    cases = rules()[-8:] if test else rules()[:-8]
    for table,(i,j,k) in cases:
        for rep in range(1 if test else 10):
            for start in range(16):
                site,goal,items = (TEST[start%4] if test else rng.choice(TRAIN))
                names = rng.sample(items,4)
                left,right = clause(i,*names[:2]),clause(j,*names[2:])
                policy = (f'At the {site}, check A passes if and only if {left}. '
                          f'Check B passes if and only if {right}. ')
                condition = ['both checks pass','at least one check passes','exactly one check passes',
                             'neither check passes','at least one check fails','A passes and B fails'][k]
                policy += f'Approval requires and is guaranteed by this condition: {condition}. '
                question = f'Is {goal} approved now?' if test else f'Does the {site} approve {goal}?'
                def render(s):
                    return policy+' '.join(f'{name}: '+('present.' if b else 'absent.')
                                            for name,b in zip(names,STATES[s]))
                state = start
                resolved = [(render(state),question)]
                history,actions,raw,labels = [],[],[],[table[state]]
                for step in range(5):
                    a = rng.randrange(4)
                    state ^= ACTIONS[a]
                    actions.append(a)
                    verb = ('Remove' if test else 'Take away') if not STATES[state][a] else ('Add' if test else 'Include')
                    history.append(verb+' '+names[a]+'.')
                    raw.append((render(start)+' Updates in order: '+' '.join(history),question))
                    resolved.append((render(state),question))
                    labels.append(table[state])
                yield resolved,raw,actions,labels


def prompts():
    return [p for _,raw,_,_ in trajectories(True) for p in raw]


def pack():
    from transformers import AutoTokenizer
    from safetensors.numpy import load_file
    from experiments.ray111_data import generate
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    teacher = Path('checkpoints/ray-v11.1/teacher.safetensors')
    soft = load_file(teacher)['soft'].reshape(-1)
    pairs = [p for g in generate() for p in g]
    assert len(soft)==len(pairs)==24576
    assert sha256(json.dumps(pairs).encode()).hexdigest()==json.loads((teacher.parent/'training.json').read_text())['digest']
    meta = {}
    with ZipFile('runs/ray123/tokens.zip') as old,ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        def add(key,rows):
            arr = np.full((len(rows),LIMIT),-1,dtype='<i4')
            for n,t in enumerate(encode(tok,rows)):
                assert len(t)<LIMIT,(key,n)
                arr[n,:len(t)] = t
            meta[key] = dict(rows=len(rows),digest=sha256(json.dumps(rows).encode()).hexdigest(),tokens_sha256=sha256(arr).hexdigest())
            z.writestr(key+'.bin',arr.tobytes())
        for key,v in json.loads(old.read('manifest.json')).items():
            if key not in ('train',):
                meta[key] = v
                z.writestr(key+'.bin',old.read(key+'.bin'))
        z.writestr('replay.y',old.read('replay.y'))
        add('teacher',pairs)
        meta['teacher']['source'] = sha256(teacher.read_bytes()).hexdigest()
        z.writestr('teacher.y',soft.astype('<f4').tobytes())
        for test,key in [(False,'train'),(True,'probe')]:
            groups = list(trajectories(test))
            add(key,[p for resolved,raw,_,_ in groups for p in resolved+raw])
            z.writestr(key+'.actions',bytes(a for _,_,acts,_ in groups for a in acts))
            if not test:
                labels = bytes(y for _,_,_,ys in groups for y in ys)
                meta[key]['labels_sha256'] = sha256(labels).hexdigest()
                z.writestr('train.y',labels)
        z.writestr('manifest.json',json.dumps(meta))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta['train'],meta['probe'])


if __name__=='__main__':
    pack()
