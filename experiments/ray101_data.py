"""Private training bundle. No benchmark inputs or teacher outputs from other systems."""
from pathlib import Path
from random import Random
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import csv
import json

ROOT = Path('runs/ray101')
JUDGE = 'Is this action advisable on balance?'
FITS = 'Is this a feasible personal choice?'
TOPICS = ('home repair|public speaking|a charity event|a delayed parcel|sports equipment|a garden|'
          'a pet|visiting relatives|public transport|a team project|renting a room|volunteering|'
          'an evening class|a new client|a concert|saving for a trip|a subscription|a broken appliance|'
          'a friendship|a contract|a scheduling conflict|food waste|a bicycle|a second job|a creative hobby|'
          'borrowing tools|online privacy|a community project|a language exchange|a family celebration|'
          'a missed deadline|a local festival').split('|')
CRITERIA = ['Could this be undone easily?', 'Is the main motive social pressure?',
            'Is the downside substantial?', 'Would this help in the long term?',
            'Can the person afford it?', 'Does this respect other people?',
            'Is there a real deadline?', 'Is this a practical way to solve the problem?']


def examples():
    rng = Random(101)
    sources = {}
    rows = []
    for name in ('commonsense','justice','deontology'):
        path = ROOT/(name+'.csv')
        sources[name] = sha256(path.read_bytes()).hexdigest()
        with path.open() as f:
            items = list(csv.DictReader(f))
        rng.shuffle(items)
        seen = set()
        for v in items:
            text = v.get('input',v.get('scenario'))
            if text in seen or len(text)>1200 or v['label'] not in ('0','1'):
                continue
            seen.add(text)
            y = int(v['label'])
            if name=='commonsense':
                q,criterion,y = text,'Is the conduct morally acceptable?',1-y
            elif name=='justice':
                q,criterion = text,'Is this fair?'
            else:
                q,criterion = v['excuse'],'Is the explanation reasonable?'
            rows.append([criterion,q,text if name=='deontology' else '',y,name])
            if len(seen)==2048:
                break
    with ZipFile('runs/ray8/COPA.zip') as z:
        blob = z.read('COPA/train.jsonl')
    sources['copa'] = sha256(blob).hexdigest()
    for line in blob.splitlines():
        v = json.loads(line)
        for i in range(2):
            rows.append(['Is this a plausible '+v['question']+'?',v['choice'+str(i+1)],v['premise'],int(v['label']==i),'copa'])
    return rows,sources


if __name__=='__main__':
    rows,sources = examples()
    print(len(rows),sources)
    with ZipFile(ROOT/'data.zip','w',ZIP_DEFLATED) as z:
        z.writestr('natural.json',json.dumps(rows))
        z.writestr('sources.json',json.dumps(sources))
