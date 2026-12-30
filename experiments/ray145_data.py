"""Balanced interventions, exhaustive short lists and archived replay."""
from itertools import permutations
from string import ascii_uppercase
from experiments.ray144_data import (Path,BASE,read,sha256,Random,json,np,ZipFile,
    ZIP_DEFLATED,Counter,fresh,pad,tokens,replay,LIMIT,MAX)

ROOT = Path('runs/ray145')
OUT = Path('checkpoints/ray-v14.5')
PARENT = OUT.parent/'ray-v14.4'
ALIASES = (('No','Yes'),('False','True'),('Incorrect','Correct'),('Not supported','Supported'))


def interventions(rng):
    seen = set()
    for i in range(192):
        while True:
            a,b = rng.sample('Ada Bo Cam Dina Eli Finn Gil Hana Ira Jo Kai Liv Max Noor Pia Raj Sam Theo'.split(),2)
            v = rng.choice(['signed','revised','returned','approved','submitted','reviewed'])
            obj = rng.choice(['proposal','contract','letter','report','application','form'])
            if (a,b,v,obj) not in seen:
                seen.add((a,b,v,obj))
                break
        if i%2:
            q = f'Did {a} {dict(signed="sign",revised="revise",returned="return",approved="approve",submitted="submit",reviewed="review")[v]} the {obj}?'
            pair = [f'{u} {v} the {obj}, not {w}.' for u,w in [(b,a),(a,b)]]
        else:
            q = 'Do the two statements have the same meaning?'
            pair = [f'{a} {v} the {obj}.\nThe {obj} was {v} by {u}.' for u in (b,a)]
        yield pair,q,ALIASES[(i//2)%len(ALIASES)]


def training(tok):
    rng = Random(145)
    rows,ids,targets,groups = [],[],[],[]
    def add(d,q,opts,y,keys):
        for perm in permutations(range(len(opts))):
            choices = '\n'.join(f'{key}. {opts[j]}' for key,j in zip(keys,perm))
            rows.append(f'Context: {d}\n{q}\n{choices}\nAnswer with the letter of the best option only.')
            ids.append(list(keys))
            targets.append([y[j] for j in perm])
    def keys(n):
        return ascii_uppercase[:n] if rng.random()<.5 else ''.join(rng.sample(ascii_uppercase,n))
    for pair,q,opts in interventions(rng):
        k = keys(2)
        groups.append(('contrast',len(rows),4))
        for y,d in enumerate(pair):
            add(d,q,opts,[1-y,y],k)
    with ZipFile('runs/ray143/tokens.zip') as z:
        def get(name):
            raw = z.read(name)
            assert sha256(raw).hexdigest()==read('checkpoints/ray-v14.3/data.json')['hashes'][name]
            return raw
        a = np.frombuffer(get('replay.bin'),'<i4').reshape(-1,LIMIT)
        info = json.loads(get('meta.json'))
    replay_ids = read('checkpoints/ray-v14.3/data.json')['replay_ids']
    chosen = [i for t in range(4) for y in (0,1) for i in rng.sample(
        [j for j,k in enumerate(replay_ids) if k//768==t and info['binary'][j]==y],32)]
    for d,q,opts,y in replay(tok,a,info['binary'],chosen):
        groups.append(('pair',len(rows),2))
        add(d,q,opts,y,keys(2))
    with ZipFile('runs/ray142/tokens.zip') as z:
        raw = z.read('teach.json')
        assert sha256(raw).hexdigest()==read('checkpoints/ray-v14.2/data.json')['hashes']['teach.json']
        texts = json.loads(raw)
    old = read('checkpoints/ray-v14.3/data.json')['train_ids']
    for w,n in [(2,96),(3,64),(4,16)]:
        for i in rng.sample([j for j,v in enumerate(info['train_width']) if v==w],n):
            d,q,opts = texts[old[i]]
            groups.append(('list',len(rows),{2:2,3:6,4:24}[w]))
            add(d,q,opts,[.5*(int(j==info['gold'][i])+p) for j,p in enumerate(info['soft'][i])],keys(w))
    pre,post = tok.apply_chat_template([dict(role='user',content='@@TEXT@@')],tokenize=False,
        add_generation_prompt=True,enable_thinking=False).split('@@TEXT@@')
    encoded = tok([pre+r+post for r in rows],add_special_tokens=False,return_attention_mask=False).input_ids
    return pad(encoded),ids,targets,groups


def pack():
    from transformers import AutoTokenizer
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    old = sum([read(f'runs/ray{i}/external.json') for i in (144,143,142,141)],[])
    cases = fresh(tok,old)
    (ROOT/'external.json').write_text(json.dumps(cases))
    audit = dict(digest=sha256((ROOT/'external.json').read_bytes()).hexdigest())
    test = [(d,q,opts) for t,d,q,opts,y in cases+old]
    ev = pad(tokens(tok,[(ctx,q,v) for d,q,opts in test for ctx in (d,'') for v in (opts,opts[::-1])]))
    tr,ids,targets,groups = training(tok)
    assert not {r.tobytes() for r in tr} & {r.tobytes() for r in ev}
    labels = [tok.encode(c,add_special_tokens=False) for c in ascii_uppercase]
    assert all(len(t)==1 for t in labels)
    info = dict(widths=[len(opts) for d,q,opts in test],targets=targets,letters=[t[0] for t in labels],
                ids=[[ascii_uppercase.index(k) for k in row] for row in ids],groups=groups)
    files = {'train.bin':tr.tobytes(),'eval.bin':ev.tobytes(),'meta.json':json.dumps(info).encode()}
    audit.update(counts=Counter(t for t,_,_ in groups),rows=len(tr),
                 hashes={k:sha256(v).hexdigest() for k,v in files.items()})
    with ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED) as z:
        for k,v in files.items():
            z.writestr(k,v)
        z.writestr('manifest.json',json.dumps(audit['hashes']))
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))
    print(len(tr),len(test),audit['counts'],max((tr!=-1).sum(1)))


if __name__=='__main__':
    pack()
