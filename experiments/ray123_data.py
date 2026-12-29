"""One initial decision and four candidate interventions per world."""
import json
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from experiments.ray12_data import BASE,LIMIT,encode

ROOT = Path('runs/ray123')
OUT = Path('checkpoints/ray-v12.3')
BITS = list(product((0,1), repeat=3))
OPS = [('both {} and {}',lambda a,b:a & b),
       ('at least one of {} or {}',lambda a,b:a | b),
       ('exactly one of {} and {}',lambda a,b:a ^ b),
       ('{} but not {}',lambda a,b:a & (1-b)),
       ('neither {} nor {}',lambda a,b:1-(a|b)),
       ('{} has the same value as {}',lambda a,b:int(a==b)),
       ('{} implies {}',lambda a,b:(1-a)|b),
       ('not both {} and {}',lambda a,b:1-(a&b))]


def rules():
    found = {}
    for (i,j,k),(fmt,f),(outer,g) in product(permutations(range(3)),OPS,OPS):
        table = tuple(g(f(v[i],v[j]),v[k]) for v in BITS)
        form = outer.format('('+fmt.format('{'+str(i)+'}','{'+str(j)+'}')+')','{'+str(k)+'}')
        found.setdefault(table,form)
    items = list(found.items())
    Random(123).shuffle(items)
    return items


def worlds(start,end,reps,seed):
    rng = Random(seed)
    names = 'pine reed lake sky bay moss jade rain dune elm oak ash fir sun'.split()
    for table,form in rules()[start:end]:
        for rep in range(reps):
            a,b,c,d = rng.sample(names,4)
            question = 'Is the rule true? '+form.format(a,b,c)
            for x in range(8):
                states = [x,x^4,x^2,x^1,x]
                noise = rng.randrange(2)
                pairs = []
                for action,s in enumerate(states):
                    facts = list(zip((a,b,c,d),(*BITS[s],noise^(action==4))))
                    if rep%2:
                        facts.reverse()
                    pairs.append(('. '.join(f'{name} is {bool(v)}' for name,v in facts)+'.',question))
                yield pairs,[table[s] for s in states]


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    train = list(worlds(0,56,32,17))
    test = list(worlds(56,68,4,91))
    assert len(test)==384
    meta = {}
    with ZipFile('runs/ray122/tokens.zip') as old,ZipFile('runs/ray121/tokens.zip') as replay,ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        for key,v in json.loads(old.read('manifest.json')).items():
            if key not in ('cal','train'):
                meta[key] = v
                z.writestr(key+'.bin',old.read(key+'.bin'))
        meta['replay'] = json.loads(replay.read('manifest.json'))['train']
        z.writestr('replay.bin',replay.read('train.bin'))
        z.writestr('replay.y',replay.read('labels.bin'))
        seen = set()
        for key,groups in [('train',train),('causal',test)]:
            pairs = [p for g,_ in groups for p in g]
            assert seen.isdisjoint(pairs)
            seen.update(pairs)
            a = np.full((len(pairs),LIMIT),-1,dtype='<i4')
            for i,t in enumerate(encode(tok,pairs)):
                assert len(t)<LIMIT
                a[i,:len(t)] = t
            meta[key] = dict(rows=len(a),distinct=len(set(pairs)),digest=sha256(json.dumps(pairs).encode()).hexdigest(),
                             tokens_sha256=sha256(a).hexdigest())
            z.writestr(key+'.bin',a.tobytes())
        y = bytes(v for _,ys in train for v in ys)
        meta['train']['labels_sha256'] = sha256(y).hexdigest()
        z.writestr('train.y',y)
        z.writestr('manifest.json',json.dumps(meta))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta['train'],meta['causal'])


if __name__=='__main__':
    pack()
