"""Strip test metadata and shuffle token sequences before the Modal upload."""
from pathlib import Path
from hashlib import sha256
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED
import json
import numpy as np
from experiments.ray12_data import BASE,LIMIT,encode

ROOT = Path('runs/ray126')
OUT = Path('checkpoints/ray-v12.6')
TASKS = ('bank','boolq','rte','science','general')
TRAIN = [
    ('I received my {} today.', 'The {} is now available.', 'I just picked up the {}.',
     'Please add my {}.', 'I finally found the {}.', 'I have a {} now.',
     'The {} is no longer missing.', 'I got the {} back.'),
    ('I lost the {}.', 'The {} is missing.', 'I no longer have my {}.',
     'Please remove the {}.', 'My {} was taken away.', 'I do not have a {} now.',
     'The {} is no longer available.', 'I left my {} behind.'),
    ('Do I need the {}?', 'I might get my {} tomorrow.', 'Please do not remove the {}.',
     'Do not add my {}.', 'I might lose the {}.', 'I will look for the {}.',
     'Leave the {} as it is.', 'Is my {} still there?')]
HOLD = [
    ('My {} has arrived.', 'I have just recovered my {}.', 'Put the {} on file.',
     'I am not missing the {} anymore.'),
    ('I misplaced my {}.', 'My {} has disappeared.', 'Take the {} off the list.',
     'The {} is not here anymore.'),
    ('What happened to the {}?', 'I may have a {} next week.', 'Keep the {} unchanged.',
     'I have not decided whether to remove my {}.')]


def memory(test):
    rng = Random(126+test)
    nouns = ('ticket passport referral wristband anchor radio manifest clearance'.split() if test
             else 'letter photo certificate key bag card seal license record entry book pass permit stamp file receipt'.split())
    patterns = HOLD if test else TRAIN
    rows = []
    for y,templates in enumerate(patterns):
        for fmt in templates:
            for n in nouns:
                for prefix in ([''] if test else ['','Hi! ','Update: ','For your information, ']):
                    rows.append((prefix+fmt.format(n),'What happened to the '+n+'? Present, absent or unchanged?',y))
    rng.shuffle(rows)
    return rows


def rephrase(q,t):
    if t=='bank':
        return 'Would this message belong in the following queue: '+q.removeprefix('Is the customer asking about ').rstrip('?')+'?'
    if t=='rte':
        return 'Can we infer this from the passage? '+q.removeprefix('Does the text entail the following statement? ')
    if t=='science':
        return 'Could this source help verify or refute the statement below? '+q.removeprefix('Is this document relevant evidence for the claim: ')
    return 'According to the passage, '+q


def pack():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    rows = json.loads(Path('runs/ray125/local.json').read_text())
    meta = {}
    def tokens(pairs):
        a = np.full((len(pairs),LIMIT),-1,dtype='<i4')
        for i,t in enumerate(encode(tok,pairs)):
            a[i,:len(t)] = t
        return a
    with ZipFile('runs/ray125/tokens.zip') as old,ZipFile('runs/ray124/tokens.zip') as src,ZipFile(ROOT/'tokens.zip','w',ZIP_DEFLATED,compresslevel=1) as z:
        def add(k,a,y=None):
            meta[k] = dict(rows=len(a),tokens_sha256=sha256(a).hexdigest(),at_limit=int((a[:,-1]>=0).sum()))
            z.writestr(k+'.bin',a.tobytes())
            if y is not None:
                meta[k]['labels_sha256'] = sha256(y).hexdigest()
                z.writestr(k+'.y',y)
        def arr(k):
            return np.frombuffer(old.read(k+'.bin'),'<i4').reshape(-1,LIMIT)
        for t in TASKS[:4]:
            add(t,arr(t+'_train'),old.read(t+'_train.y'))
        idx = np.random.default_rng(126).choice(12000,2048,replace=False)
        add('general',np.frombuffer(src.read('train.bin'),'<i4').reshape(-1,11,LIMIT)[idx,10],
            np.frombuffer(src.read('train.y'),'u1').reshape(-1,6)[idx,5].tobytes())
        base = np.concatenate([arr(t) for t in TASKS[:4]])
        paraphrases = [(d,rephrase(q,t)) for t in TASKS[:4] for d,q,y in rows[t]]
        edited = tokens(paraphrases)
        # Keep identical context and exclude any rewrites that introduce truncation.
        keep = edited[:,-1]<0
        edited[~keep] = base[~keep]
        probe = arr('probe').reshape(-1,11,LIMIT)[:,6:].reshape(-1,LIMIT)
        blind = np.concatenate([base,edited,probe,arr('transfer'),arr('fresh')])
        order = np.random.default_rng(726).permutation(len(blind))
        add('blind',blind[order])
        (ROOT/'order.json').write_text(json.dumps(dict(order=order.tolist(),keep=keep.tolist())))
        for test,key in [(False,'edits'),(True,'language')]:
            examples = memory(test)
            add(key,tokens([(d,q) for d,q,y in examples]),None if test else bytes(y for d,q,y in examples))
        z.writestr('manifest.json',json.dumps(meta))
    (OUT/'data.json').write_text(json.dumps(meta,indent=2))
    print(meta['blind'],keep.sum())


if __name__=='__main__':
    pack()
