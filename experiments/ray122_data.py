"""Generate decision squares and pack unlabeled evaluation inputs."""
import json
from hashlib import sha256
from itertools import islice
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from experiments.ray12_data import BASE, LIMIT, encode, test_sets
from experiments.ray121_data import ROOT as OLD, rows

ROOT = Path('runs/ray122')
OUT = Path('checkpoints/ray-v12.2')
N = 950848
PREFIX = ['', 'Given these facts, ', 'Based on the report, ', 'In this case, ',
          'As things stand, ', 'According to the record, ']
QUESTIONS = [
    ('is there enough?', 'is there a shortage?'),
    ('can the request be met?', 'will the request go unmet?'),
    ('can we supply the required amount?', 'do we need more?'),
    ('is the available stock sufficient?', 'is the stock insufficient?'),
    ('can we cover the demand?', 'does demand exceed supply?')]
ITEMS = 'tents blankets mugs helmets radios trucks desks pillows crates tickets maps uniforms'.split()


def square(a,b,q,r):
    return [(d,t) for d in (a,b) for t in (q,r)]


def scenes(count,seed):
    rng = Random(seed)
    for i in range(count):
        mid = rng.randint(10,980)
        hi,lo = mid+rng.randint(1,9),mid-rng.randint(1,9)
        x,y = rng.sample(ITEMS,2)
        p = rng.choice(PREFIX)
        if i%4==0:
            q,r = rng.choice(QUESTIONS)
            fmt = rng.choice(['{} '+x+' available. Requested: ', 'Stock of '+x+': {}. Demand: ',
                              'We have {} '+x+'. We need '])+str(mid)+'.'
        elif i%4==1:
            q,r = f'are there more {x} than {y}?',f'are there fewer {x} than {y}?'
            fmt = f'{y}: {mid}. {x}: {{}}.'
        elif i%4==2:
            q,r = 'does the entry violate the cap?', 'is the entry allowed?'
            fmt = f'Maximum allowed: {mid} {x}. Entry: {{}} {x}.'
        else:
            q,r = 'is the target reached?', 'are we below target?'
            fmt = f'Collected {{}} {x}. Target: {mid}.'
        yield square(fmt.format(hi),fmt.format(lo),p+q,p+r),hi-lo


def fresh():
    """Unseen settings and operators. Each first state satisfies q only."""
    rng = Random(122713)
    for name in ('altitude','frost','interval','parity','relay','order','switch','exception'):
        names = rng.sample('Mira Dax Sol Ivo Una Jae Lio Zed Veo Vix Mel Kim Bo Liz Ali Fay Gil Bea Pol Xin'.split(),20)
        for i,n in enumerate(rng.sample(range(24,782,2),20)):
            a,b,c = names[i],names[i-1],names[i-2]
            cases = {
                'altitude':(f'Drone altitude {n+1} m. Roof at {n} m.',f'Drone altitude {n-1} m. Roof at {n} m.','Is the drone above the roof?','Is it below the roof?'),
                'frost':(f'Поріг замерзання {n} K. Зразок має {n-1} K.',f'Поріг замерзання {n} K. Зразок має {n+1} K.','Температура нижча за поріг?','Температура вища за поріг?'),
                'interval':(*(f'Channel {v}. Receivers listen from {n-3} through {n+3}.' for v in (n,n+4)),'Is the channel in range?','Is it outside the band?'),
                'parity':(f'{n} dancers.',f'{n+1} dancers.','Can everyone form pairs?','Will one be left over after pairing?'),
                'relay':(*(f'{a} hands the seal to {b}. {b} hands it to {v}.' for v in (c,a)),f'Does {c} end up with the seal?',f'Does {a} end up with the seal?'),
                'order':(*(f'{a} finished before {b}. {b} finished before {c}. {v} wins.' for v in ('First','Last')),f'Did {a} win?',f'Did {c} win?'),
                'switch':(*(f'{a} starts with the light off and toggles it {v}.' for v in ('once','twice')),'Is it on now?','Is it off now?'),
                'exception':(*(f'Every pilot except {v} may board. {a} and {b} are pilots.' for v in (b,a)),f'Can {a} board?',f'Can {b} board?')}
            yield name,square(*cases[name])


def pack():
    from transformers import AutoTokenizer
    from safetensors.numpy import load_file
    from experiments.ray111_data import generate
    from experiments.ray8_data import snli
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    tests,_ = test_sets()
    tests['fresh'] = [p for _,g in fresh() for p in g]
    tests['cal'] = [p for g,_ in scenes(512,333) for p in g]
    teacher = Path('checkpoints/ray-v11.1/teacher.safetensors')
    soft = load_file(teacher)['soft'].reshape(-1)
    synth = [p for g in generate() for p in g]
    natural = rows()[12288:]+[(d,'Does the text imply this? '+q,y) for d,q,_,y in islice(snli(),318192,330480)]
    assert len(soft)==len(synth)==len(natural)==24576
    forbidden = set(p for pairs in tests.values() for p in pairs)
    assert not forbidden.intersection(synth+[(d,q) for d,q,_ in natural])
    groups = list(scenes(N//4,122))
    train = [p for g,_ in groups for p in g]+synth+[(d,q) for d,q,_ in natural]
    # Replace calibration collisions with unseen prompt formulations.
    tests['cal'] = [(d,'For calibration, '+q) for d,q in tests['cal']]
    assert set(train).isdisjoint(p for pairs in tests.values() for p in pairs)
    labels = np.r_[np.tile([1,0,0,1],(N+len(synth))//4),[y for _,_,y in natural]].astype('<f4')
    labels[N:N+len(soft)] = .65*labels[N:N+len(soft)]+.35*soft
    change = np.array([v for _,v in groups],'<f4')
    assert len(train)==len(labels)==1000000
    with ZipFile(OLD/'tokens.zip') as old,ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        meta = json.loads(old.read('manifest.json'))
        for key,pairs in dict(**tests,train=train).items():
            digest = sha256(json.dumps(pairs).encode()).hexdigest()
            if key in meta and key!='train':
                assert meta[key]['digest']==digest
                z.writestr(key+'.bin',old.read(key+'.bin'))
                continue
            arr = np.full((len(pairs),LIMIT),-1,dtype='<i4')
            for i in range(0,len(pairs),8192):
                for j,t in enumerate(encode(tok,pairs[i:i+8192])):
                    arr[i+j,:len(t)] = t
            meta[key] = dict(rows=len(pairs),distinct=len(set(pairs)),digest=digest,tokens_sha256=sha256(arr).hexdigest())
            print(key,meta[key],flush=True)
            z.writestr(key+'.bin',arr.tobytes())
        for k,v in [('labels',labels),('change',change)]:
            z.writestr(k+'.f32',v.tobytes())
            meta['train'][k] = sha256(v).hexdigest()
        meta['train']['teacher'] = sha256(teacher.read_bytes()).hexdigest()
        z.writestr('manifest.json',json.dumps(meta))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    pack()
