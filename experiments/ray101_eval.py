"""Private Yesman inference. Only aggregate metrics leave the ignored directory."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.ray_v101 import Judgment,CKPT,JUDGE,FITS

PRIVATE = Path('runs/yesman')
KEYS = ('jev','ray','core101')


def band(x):
    return 'yes' if x>.6 else 'no' if x<.4 else 'maybe'


def metrics(rows,k):
    ctx = [r for r in rows if r['set']=='context']
    groups = defaultdict(list)
    for r in ctx:
        groups[r['id']].append(r[k])
    gaps = [abs(a[k]-b[k]) for a in ctx if a['lang']=='en' for b in ctx
            if b['lang']!='en' and a['id']==b['id']]
    field,cat,i = dict(jev=('fits','kind',0),ray=('valid','category',1),
                       core101=('fits101','category101',2))[k]
    bars = [pair for r in ctx for pair in r['bars'].values()]
    result = dict(counts=dict(Counter(band(r[k]) for r in rows)),
                  agree=sum(band(r[k])==band(r['jev']) for r in rows),
                  mae=float(np.mean([abs(r[k]-r['jev']) for r in rows])),
                  corr=float(np.corrcoef([r[k] for r in rows],[r['jev'] for r in rows])[0,1]),
                  all_lang=sum(len(set(map(band,v)))==1 for v in groups.values()),
                  gap=float(np.mean(gaps)),category=sum(r[cat]==r['kind'] for r in ctx),
                  real=sum(r[field]>=.5 for r in ctx if not r['bad']),
                  nonsense=sum(r[field]<.5 for r in ctx if r['bad']),
                  fits_brier=float(np.mean([(r[field]-(not r['bad']))**2 for r in ctx])),
                  bars=sum(band(v[0])==band(v[i]) for v in bars))
    for group in ('short','long','context','uk','en','fr','es'):
        items = [r for r in rows if group in (r['set'],r['lang'])]
        result[group] = dict(n=len(items),same=sum(band(r[k])==band(r['jev']) for r in items))
    return result


def compare(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['id']].append(int(band(r['core101'])==band(r['jev']))-int(band(r['ray'])==band(r['jev'])))
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    idx = np.random.default_rng(101).integers(len(groups),size=(5000,len(groups)))
    draws = sums[idx].sum(1)/sizes[idx].sum(1)
    return dict(n=len(rows),groups=len(groups),delta=float(sums.sum()/len(rows)),
                ci=np.percentile(draws,[2.5,97.5]).tolist(),**{k:metrics(rows,k) for k in KEYS})


@torch.inference_mode()
def categories(model,queries,criteria):
    # Retrieval uses the untouched checkpoint, not the judgment layers.
    from transformers import AutoModel
    from experiments.ray_v101 import E5
    encoder = AutoModel.from_pretrained(E5,local_files_only=True).eval()
    def embed(texts):
        x = model.tok(texts,padding=True,truncation=True,max_length=512,return_tensors='pt')
        h = encoder(**x).last_hidden_state
        return F.normalize((h*x.attention_mask[...,None]).sum(1),dim=-1)
    q = embed(['query: '+v for v in queries])
    p = embed(['passage: '+v for v in criteria.values()])
    return [list(criteria)[i] for i in (q@p.T).argmax(1).tolist()]


def main():
    sys.path.insert(0,str(Path.home()/'code/yesman/eval'))
    import probe
    rows = json.loads((PRIVATE/'rows.json').read_text())
    from experiments.ray101_baseline import read
    for r,(source,_) in zip(rows,read(probe),strict=True):
        assert all(r[k]==v for k,v in source.items())
    assert len(rows)==158 and len({(r['q'],r['d']) for r in rows})==158
    keys = set(json.loads((CKPT/'question-hashes.json').read_text()))
    assert not any(sha256(r['q'].casefold().strip().encode()).hexdigest() in keys for r in rows)
    torch.set_num_threads(4)
    model = Judgment().load()
    ctx = [r for r in rows if r['set']=='context']
    assert len(ctx)==72
    for field,c,items in [('core101',JUDGE,rows),('fits101',FITS,ctx)]:
        for r,v in zip(items,model.rate([(c,r['q'],r['d']) for r in items]),strict=True):
            r[field] = v
    for r,v in zip(ctx,categories(model,[r['q'] for r in ctx],probe.KIND_CRITERIA),strict=True):
        r['category101'] = v
    bars = [(r,r['kind']+'_'+n,c) for r in ctx for n,c in probe.TOPICS[r['kind']]]
    for (r,k,_),v in zip(bars,model.rate([(c,r['q'],r['d']) for r,k,c in bars]),strict=True):
        r['bars'][k].append(v)
    stats = compare(rows)
    stats['truncated'] = sum(len(model.tok.encode(f"query: {JUDGE} Question: {r['q']} Context: {r['d']}"))>512 for r in rows)
    stats['baseline_truncated'] = sum(r['cut'] for r in rows)
    stats['files'] = {name:sha256((Path.home()/'code/yesman/eval/results'/name).read_bytes()).hexdigest()
                      for name in sorted({r['file'] for r in rows})}
    (PRIVATE/'core101.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print('agreement',stats['core101']['agree'],flush=True)
    torch.set_num_threads(1)
    stats['ms'] = {}
    for key in ('ray','core101'):
        times = []
        for r in rows[:10]+rows:
            start = perf_counter()
            if key=='ray':
                model.core.score([(r['d'],r['q'])])
            else:
                model.judge(r['q'],r['d'])
            times.append((perf_counter()-start)*1000)
        stats['ms'][key] = np.percentile(times[10:],[50,95]).tolist()
    (CKPT/'yesman.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
