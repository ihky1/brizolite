"""Crossed frozen and adapted binders. Never tune on the external splits."""
import json
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
import torch
from safetensors.torch import load_file
from experiments.ray97_eval import (panels,PRIMARY,new_rules,implicit,implicit_score,
                                    summarize,evaluate_panel,speed,intervals,ARMS)
from experiments.ray97_prism import Prism,worlds,planning,features,constrained
from experiments.prism08_data import alchemy,COMMON,ORD
from experiments.prism07_data import WORD
from experiments.ray_v97 import Scaled,SEEDS,CKPT as OLD,evaluate
from experiments.ray_v98 import CKPT,restore,verify

MODELS = ('68m_base','68m_qwen','core')


def validation(task):
    with ZipFile(f'runs/ray8/{task}.zip') as z:
        blob = z.read(f'{task}/val.jsonl')
    return [json.loads(x) for x in blob.splitlines()],sha256(blob).hexdigest()


@torch.inference_mode()
def probe(net):
    def scores(texts):
        out = []
        for i in range(0,len(texts),32):
            x = net.tok(texts[i:i+32],padding=True,truncation=True,max_length=96,return_tensors='pt')
            out.extend(net(x.input_ids)[1].mean(1).tolist())
        return np.array(out)
    result = {}
    for task in ('RTE','COPA'):
        rows,digest = validation(task)
        if task=='RTE':
            s = scores([f"Entailed? {r['hypothesis']} [SEP] {r['premise']}" for r in rows])
            y = np.array([r['label']=='entailment' for r in rows])
            pred = s>=0
        else:
            s = scores([f"True? {r['question']}: {r[k]} [SEP] {r['premise']}" for r in rows
                        for k in ('choice1','choice2')])
            y = np.array([r['label'] for r in rows])
            pred = s.reshape(-1,2).argmax(1)
        result[task] = dict(n=len(y),sha256=digest,accuracy=float((pred==y).mean()),
                            majority=float(max(y.mean(),1-y.mean())),correct=(pred==y).tolist())
    return result


@torch.inference_mode()
def human_commands(binder):
    rows = [r for r in alchemy('test') if r['label'][0] in COMMON]
    short = [r for r in rows if 0<len(WORD.findall(r['text']))<=40]
    hits = 0
    missing = len(rows)-len(short)
    for i in range(0,len(short),64):
        batch = short[i:i+64]
        texts = [r['text'].lower() for r in batch]
        op,ptr = binder.binder(*features(texts,binder.encoder,binder.vocab,'cpu'))
        for t,r,o,p in zip(texts,batch,op.argmax(-1).tolist(),ptr.tolist()):
            action = constrained(ORD,t,o,p)
            missing += action is None
            hits += action==tuple(r['label'])
    return dict(n=len(rows),unhandled=missing,correct=hits,accuracy=hits/len(rows))


def plans(runs,adapt):
    binder = Prism()
    if adapt:
        binder.binder.load_state_dict(load_file(CKPT/'binder.safetensors'))
    report,outputs = worlds(binder)
    report['alchemy'] = human_commands(binder)
    gold = [evaluate(p) for q,p in new_rules()]
    correct = (outputs['oracle'][:,None,:,:]&np.array(gold)[None,:,None,None])!=0
    valid = correct.sum(2)==1
    target = correct.argmax(2)
    report['decisions'] = int(valid.sum())
    report['selection'] = {}
    for arm in (*MODELS,'reference'):
        masks = [gold] if arm=='reference' else [s['medals']['masks'] for s in runs[arm]]
        report['selection'][arm] = {k:float(np.mean([planning(v,m,valid,target).sum()/valid.sum()
                                                     for m in masks])) for k,v in outputs.items()}
    return report


def main():
    torch.set_num_threads(1)
    sets,groups = panels()
    prompts = [q for k in PRIMARY for q,_ in sets[k]]
    train = {q.lower() for t in json.loads((CKPT/'teacher.json').read_text())['accepted'] for q,_ in verify(t)}
    assert not train.intersection(q.lower() for v in sets.values() for q,_ in v)
    runs = json.loads((OLD/'predictions.json').read_text())
    runs['core'] = []
    summary = {}
    for arm in MODELS:
        external = []
        for seed in SEEDS:
            net = restore(seed) if arm=='core' else Scaled(arm,seed).restore(seed)
            if seed==17:
                latency = speed(net,prompts)
            if arm=='core':
                scores = {k:evaluate_panel(net,v) for k,v in sets.items()}
                scores['implicit'] = implicit_score(net,implicit())
                runs[arm].append(scores)
            external.append(probe(net))
        summary[arm] = {k:summarize(runs[arm],v) for k,v in {**groups,'medals':['medals']}.items()}
        summary[arm].update(speed=latency,external=external,
                            implicit=float(np.mean([s['implicit']['exact'] for s in runs[arm]])))
        print(arm,summary[arm]['primary']['paired'],flush=True)
    summary['ci'] = intervals(dict(zip(ARMS,[runs[a] for a in (*MODELS,'core')])),sets)['size_base']
    (CKPT/'summary.json').write_text(json.dumps(summary,indent=2))
    (CKPT/'predictions.json').write_text(json.dumps(runs['core']))
    torch.set_num_threads(3)
    (CKPT/'prism.json').write_text(json.dumps({k:plans(runs,k=='adapted') for k in ('original','adapted')},indent=2))


if __name__=='__main__':
    main()
