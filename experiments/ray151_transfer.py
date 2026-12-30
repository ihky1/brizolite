"""Additional CPU evaluation on two sources excluded by the Nova-15 training quotas."""
import sys
import torch
import pyarrow.parquet as pq
from experiments.ray96_stream import ROOT as CACHE
from experiments.ray151_data import OUT,ROOT,json,sha256,Random
from experiments.ray151_predict import Hypothesis,Decision,hypothesis
from experiments.ray15_format import compatibility,direct

TASKS = {
    'zeroshot/twitter-financial-news-sentiment': (['Bearish','Bullish','Neutral'],
        ['What is the market sentiment of this financial news?','Which label describes the outlook for investors?']),
    'mteb/amazon_counterfactual': (['No','Yes'],
        ['Does the review describe a hypothetical alternative to reality?',
         'Is the reviewer discussing what could have happened differently?'])}


def build():
    rng = Random(151)
    rows = []
    for src in json.load(open('docs/RAY_TRAIN.json')):
        if src['repo'] not in TASKS:
            continue
        labels,questions = TASKS[src['repo']]
        records = []
        for f in src['files']:
            path = CACHE/f['local']
            assert sha256(path.read_bytes()).hexdigest()==f['sha256']
            records.extend(pq.read_table(path).to_pylist())
        rng.shuffle(records)
        seen = set()
        counts = [0]*len(labels)
        for r in records:
            text,y = r['text'].strip(),r['label']
            if not 30<=len(text)<=150 or text.casefold() in seen or counts[y]>=120//len(labels):
                continue
            if 'label_text' in r:
                assert (r['label_text']=='counterfactual')==bool(y)
            counts[y]+=1
            seen.add(text.casefold())
            opts = rng.sample(labels,len(labels))
            for q in questions:
                rows.append([src['repo'],text,q,opts,opts.index(labels[y])])
        assert sum(counts)==120
    assert len(rows)==480
    return rows


def evaluate(model,mode,fmt,rows,collect=False):
    prompts = []
    for _,d,q,opts,y in rows:
        prompts.extend([fmt(d,q,opts)] if mode=='direct' else [fmt(d,q,o) for o in opts])
    raw,parts = [],[]
    if collect:
        from experiments.ray_v15 import prior
        def capture(head,args):
            raw.append(prior('compat',args[0],model.proj))
        hook = model.heads['compat'].register_forward_pre_hook(capture)
    for i in range(0,len(prompts),12):
        parts.append(model._scores(prompts[i:i+12],mode).reshape(-1,6 if mode=='direct' else 1))
        if i%120==0:
            print('Scored',i+len(parts[-1]),'of',len(prompts),flush=True)
    if collect:
        hook.remove()
        return dict(adapter=measure(torch.cat(raw),rows,mode,1.),
                    hyp=measure(torch.cat(parts),rows,mode,model.stats[mode]['final_T']))
    return measure(torch.cat(parts),rows,mode,model.stats[mode]['final_T'])


def measure(scores,rows,mode,temperature):
    hits,probs = [],[]
    offset = 0
    for _,d,q,opts,y in rows:
        n = len(opts)
        z = scores[offset,:n] if mode=='direct' else scores[offset:offset+n,0]
        offset += 1 if mode=='direct' else n
        probs.append((z/temperature).softmax(0).tolist())
        hits.append(int(z.argmax())==y)
    result = {}
    for i in (0,240):
        h = hits[i:i+240]
        result[rows[i][0]] = dict(correct=sum(h),both=sum(a and b for a,b in zip(h[::2],h[1::2])),
                                   original=sum(h[::2]),alternate=sum(h[1::2]))
    print(mode,result,flush=True)
    return dict(tasks=result,p=probs)


if __name__=='__main__':
    torch.set_num_threads(4)
    rows = build()
    digest = sha256(json.dumps(rows).encode()).hexdigest()
    if sys.argv[1]=='parent':
        model = Decision()
        data = dict(digest=digest,direct=evaluate(model,'direct',direct,rows),
                    compat=evaluate(model,'compat',compatibility,rows),
                    compiler=evaluate(model,'compat',hypothesis,rows))
        (ROOT/'parent.json').write_text(json.dumps(data))
    else:
        data = json.loads((ROOT/'parent.json').read_text())
        assert digest==data['digest']
        model = Hypothesis()
        data.update(evaluate(model,'compat',hypothesis,rows,collect=True))
        a = model.choose(*rows[0][1:4])
        assert max(abs(p-q) for p,q in zip(a,data['hyp']['p'][0]))<.001
        (OUT/'transfer.json').write_text(json.dumps(data))
