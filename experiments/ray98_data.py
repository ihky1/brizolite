"""Private training bundle. Never archive benchmark data with training data."""
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from zipfile import ZipFile, ZIP_DEFLATED
from experiments.ray8_data import snli
from experiments.ray81_data import bool_split
from experiments.prism07_data import POOL,command,sample_action,TRAIN

ROOT = Path('runs/ray98')


def external():
    from itertools import islice
    rows = [('Entailed?',q,x,y) for x,q,_,y in islice(snli(),12000)]
    rows += [('True?',r['question'],r['passage'],int(r['label'])) for r in bool_split()[0][:6000]]
    articles = json.loads(Path('runs/ray81/squad.json').read_text())['data']
    for article in articles:
        for p in article['paragraphs']:
            for q in p['qas']:
                rows.append(('Evidence?',q['question'],p['context'],int(not q['is_impossible'])))
    rng = Random(98)
    result = []
    for task in ('Entailed?', 'True?', 'Evidence?'):
        for label in (0,1):
            pool = sorted({f'{t} {q} [SEP] {x}' for t,q,x,y in rows if t==task and y==label})
            result.extend((s,label) for s in rng.sample(pool,2048))
    return result


def commands():
    rng = Random(98)
    extra = ['shift {n} units out of {a} and into {b}', 'raise {a} by {n} units',
             'reduce {a} by {n}', 'exchange the levels of {a} and {b}',
             'set {b} equal to {a}', 'when {a} exceeds {b} give one from {a} to {b}']
    old = TRAIN.copy()
    try:
        for k,t in zip(TRAIN,extra,strict=True):
            TRAIN[k] = (*TRAIN[k],t,t,t)
        return [vars(command(rng,rng.sample(POOL,4),sample_action(rng,4))) for _ in range(8192)]
    finally:
        TRAIN.update(old)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    sources = ['runs/ray8/snli.parquet','runs/prism10/boolq.zip','runs/ray81/squad.json']
    with ZipFile(ROOT/'data.zip','w',ZIP_DEFLATED) as z:
        z.writestr('rows.json',ZipFile('runs/ray97/data.zip').read('rows.json'))
        z.writestr('real.json',json.dumps(external()))
        z.writestr('commands.json',json.dumps(commands()))
        z.writestr('sources.json',json.dumps({s:sha256(Path(s).read_bytes()).hexdigest() for s in sources}))
