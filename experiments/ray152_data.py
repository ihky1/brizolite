"""Freeze four public panels independently of training."""
from experiments.ray15_data import read,reorder,Random,json,sha256,Path,pq,Counter
ROOT = Path('runs/ray152')
OUT = Path('checkpoints/ray-v15.2')
TASKS = ('movie','paws','emotion','intent2')


def freeze():
    rows,src = [],{}
    rng = Random(152)
    seen = {d.strip().casefold() for i in [15,145,144,143,142,141]
            for _,d,q,o,y in read(f'runs/ray{i}/external.json')}
    for k in TASKS:
        info = read(ROOT/(k+'.json'))
        path = ROOT/(k+'.parquet')
        table = pq.read_table(path)
        fields = json.loads(table.schema.metadata[b'huggingface'])['info']['features']
        file = next(x['rfilename'] for x in info['siblings'] if 'test' in x['rfilename'] and x['rfilename'].endswith('.parquet'))
        src[k] = dict(repo=info['id'],revision=info['sha'],license=info['cardData']['license'],
                      file=file,sha256=sha256(path.read_bytes()).hexdigest())
        pool = table.to_pylist()
        rng.shuffle(pool)
        counts = Counter()
        for r in pool:
            d = r.get('text','')
            y = r.get('label',r.get('intent'))
            if k=='movie':
                q,opts = 'What is the sentiment of this movie review?', ['Negative','Positive']
            elif k=='paws':
                d = 'First: '+r['sentence1']+'\nSecond: '+r['sentence2']
                q,opts = 'Do these two sentences mean the same thing?', ['No','Yes']
            elif k=='emotion':
                q,opts = 'Which emotion best describes the writer’s feelings?',fields['label']['names']
            else:
                q = 'What does this user want to do?'
                names = fields['intent']['names']
                if names[y]=='oos':
                    continue
                choices = [names[y]]+rng.sample([v for v in names if v not in ('oos',names[y])],3)
                opts = [s.replace('_',' ') for s in choices]
                y = 0
            key = d.strip().casefold()
            if key in seen or len(d)>360 or (len(opts)==2 and counts[y]>=40):
                continue
            seen.add(key)
            counts[y]+=1
            rows.append([k,*reorder(rng,d,q,opts,y)])
            if sum(counts.values())==80:
                break
        assert sum(counts.values())==80
    raw = json.dumps(rows).encode()
    (ROOT/'external.json').write_bytes(raw)
    (OUT/'external.json').write_text(json.dumps(dict(digest=sha256(raw).hexdigest(),sources=src),indent=2))


if __name__=='__main__':
    freeze()
