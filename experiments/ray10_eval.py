"""One fixed seed and matched candidate pools. Evaluate either side independently."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from experiments.ray_v10 import CKPT,Universal,alignment,transitions
from experiments.ray_v98 import restore
from experiments.ray98_eval import validation
from experiments.ray97_eval import panels,PRIMARY,evaluate_panel
from experiments.ray82_eval import alchemy,retrieval,ndcg,DATA
from experiments.prism07_data import step

TASKS = ('rte','copa','boolq','scifact','alchemy')


@torch.inference_mode()
def score(net,pairs,task='binary'):
    if isinstance(net,Universal):
        return np.array(net.score(pairs,task))
    prefix = {'binary':'True?', 'ranking':'Evidence?', 'action':'True?', 'rte':'Entailed?'}[task]
    result = []
    for i in range(0,len(pairs),64):
        texts = [f'{prefix} {q} [SEP] {d}' for d,q in pairs[i:i+64]]
        x = net.tok(texts,padding=True,truncation=True,max_length=96,return_tensors='pt')
        result.extend(net(x.input_ids)[1].mean(1).tolist())
    return np.array(result)


def grouped(net,pools,task):
    logits = score(net,[p for pool in pools for p in pool],task)
    return np.split(logits,np.cumsum(list(map(len,pools)))[:-1])


def tasks(net):
    hits,extra = {},{}
    rte,rhash = validation('RTE')
    copa,chash = validation('COPA')
    extra['hashes'] = dict(rte=rhash,copa=chash)
    for name in ('boolq.jsonl','scifact.zip'):
        extra['hashes'][name] = sha256((DATA/name).read_bytes()).hexdigest()
    new = isinstance(net,Universal)
    r = [(v['premise'],('Does the text imply this? ' if new else '')+v['hypothesis']) for v in rte]
    logit = score(net,r,'binary' if new else 'rte')
    y = np.array([v['label']=='entailment' for v in rte])
    hits['rte'] = (logit>=0)==y
    c = [(v['premise'],v['question']+': '+v[k]) for v in copa for k in ('choice1','choice2')]
    hits['copa'] = score(net,c).reshape(-1,2).argmax(1)==[v['label'] for v in copa]
    rows = [json.loads(x) for x in (DATA/'boolq.jsonl').read_text().splitlines()]
    pairs = [(r['passage'],r['question']+'?') for r in rows]
    logits = score(net,pairs)
    y = np.array([bool(v['label']) for v in rows])
    hits['boolq'] = (logits>=0)==y
    extra['boolq_brier'] = float(((1/(1+np.exp(-logits))-y)**2).mean())
    print('binary complete',flush=True)
    pools,gold,counts = zip(*retrieval(DATA/'scifact.zip'))
    scores = grouped(net,pools,'ranking')
    hits['scifact'] = np.array([ndcg([g[j] for j in np.argsort(-s,kind='stable')],n)
                                for s,g,n in zip(scores,gold,counts,strict=True)])
    extra['bm25'] = float(np.mean([ndcg(g,n) for g,n in zip(gold,counts)]))
    print('retrieval complete',flush=True)
    pools,labels = zip(*alchemy())
    scores = grouped(net,pools,'action')
    hits['alchemy'] = np.array([g[s.argmax()] for s,g in zip(scores,labels,strict=True)])
    extra['unhandled'] = sum(not any(g) for g in labels)
    extra['action_candidates'] = sum(map(len,pools))
    extra['action_random'] = float(np.mean([np.mean(g) for g in labels]))
    return hits,extra


@torch.inference_mode()
def prism(net):
    x,target,bank = alignment(net.tok,1024,'cpu',True)
    z = torch.cat([net.state(net.embed(b)).view(-1,4,256) for b in x.split(64)])
    pred = (z@bank.T).argmax(-1)
    oracle = (target@bank.T).argmax(-1)
    rows = list(transitions(len(x),True))
    gold = torch.tensor([step(s,a) for _,_,s,a in rows])
    initial = torch.tensor([s for _,_,s,a in rows])
    changed = (gold!=initial).any(1)
    ok = (pred==gold).all(1)
    return dict(n=len(x),cosine=F.cosine_similarity(z,target,dim=-1).mean().item(),
                exact=ok.float().mean().item(),changed_n=int(changed.sum()),
                changed=ok[changed].float().mean().item(),copy=(~changed).float().mean().item(),
                gold_action=(oracle==gold).all(1).float().mean().item())


def compare(a,b):
    rng = np.random.default_rng(10)
    effects = {}
    draws = []
    for k in TASKS:
        diff = np.array(b['hits'][k],float)-a['hits'][k]
        values = np.concatenate([rng.choice(diff,(200,len(diff))).mean(1) for _ in range(25)])
        draws.append(values)
        effects[k] = dict(delta=float(diff.mean()),ci=np.percentile(values,[2.5,97.5]).tolist())
    effects['macro'] = dict(delta=b['macro']-a['macro'],ci=np.percentile(np.mean(draws,0),[2.5,97.5]).tolist())
    return effects


def run(key):
    torch.set_num_threads(4)
    net = Universal().load() if key=='core10' else restore(17)
    hits,report = tasks(net)
    report['hits'] = {k:v.tolist() for k,v in hits.items()}
    report['scores'] = {k:float(v.mean()) for k,v in hits.items()}
    report['macro'] = float(np.mean(list(report['scores'].values())))
    sets,_ = panels()
    scores = [evaluate_panel(net,sets[k]) for k in PRIMARY]
    report['rules'] = {k:float(np.mean([s[k] for s in scores])) for k in ('paired','exact','brier')}
    if key=='core10':
        report['prism'] = prism(net)
    torch.set_num_threads(1)
    elapsed = []
    for r in validation('RTE')[0][:276]:
        t = perf_counter()
        score(net,[(r['premise'],r['hypothesis'])],'binary' if key=='core10' else 'rte')
        elapsed.append((perf_counter()-t)*1000)
    report['ms'] = np.percentile(elapsed[20:],[50,95]).tolist()
    CKPT.mkdir(exist_ok=True,parents=True)
    (CKPT/f'{key}.json').write_text(json.dumps(report,indent=2))
    print(key,report['scores'],report['macro'],flush=True)
    if all((CKPT/f'{k}.json').exists() for k in ('core98','core10')):
        effect = compare(*(json.loads((CKPT/f'{k}.json').read_text()) for k in ('core98','core10')))
        (CKPT/'effect.json').write_text(json.dumps(effect,indent=2))


if __name__=='__main__':
    assert sys.argv[1] in ('core98','core10')
    run(sys.argv[1])
