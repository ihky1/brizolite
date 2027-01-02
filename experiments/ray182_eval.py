"""Matched replay of the held-out decisions, with unsupported cases counted as failures."""
from collections import Counter
import numpy as np
from experiments.ray182_data import (OUT,ROOT,PARENT,SEEDS,OPS,words,eligible,challenge,sha256,json)
from experiments.ray182_predict import executor, execute, symbolic, parse_line, answer, header, verify
from experiments.ray181_data import evaluation, triples, FAMILIES
from experiments.ray181_eval import ci, means

KEYS = ('base','know','ettin')
DISTINCT = np.arange(720)%3!=1


def read(file):
    return json.loads(file.read_text())


def valid_pair(pred,true):
    return pred[1:]==true[1:] or (true[0]==8 and pred[1:]==true[:0:-1])


def panel(prism,items,lines,raw,constrained=False):
    n = len(items)
    steps = len(items[0][2])
    truth = np.array([s for r,s,a in items])
    initial = np.zeros(n,bool)
    action = np.zeros((n,steps),bool)
    role = np.zeros_like(action)
    operation = np.zeros_like(action)
    quantity = np.zeros_like(action)
    copy = (truth[:,1:]==truth[:,:1]).all(2)
    changed = (truth[:,1:]!=truth[:,:-1]).any(2)
    states = np.full((n,steps,4),-1)
    memories,errors = {},Counter()
    for i,((r,g,acts),idx) in enumerate(zip(items,lines,strict=True)):
        text = r[1].splitlines()
        out = [tuple(x[j] for x in raw) for j in idx]
        try:
            names,values = header(text[0],out[0])
        except ValueError as exc:
            errors[str(exc)]+=1
            continue
        initial[i] = values==list(g[0]) and names==[w for w in words(text[0]) if w[0].isupper()][-4:]
        parsed = []
        reason = None
        for j,(t,s,a) in enumerate(zip(text[1:],out[1:-1],acts,strict=True)):
            try:
                p = parse_line(t,s,names,constrained=constrained)
            except ValueError as exc:
                reason = str(exc)
                continue
            parsed.append(p)
            role[i,j] = valid_pair(p,a)
            operation[i,j] = OPS[p[0]][0]==OPS[a[0]][0]
            quantity[i,j] = p[0]<8 and OPS[p[0]][1]==OPS[a[0]][1]
            action[i,j] = role[i,j] and p[0]==a[0]
        if reason:
            errors[reason]+=1
        else:
            memories[i] = dict(names=names,initial=values,actions=parsed)
    predictions = np.full(n,-1)
    mismatch = 0
    for i,path in zip(memories,execute(prism,list(memories.values())),strict=True):
        m = memories[i]
        mismatch += int(path!=symbolic(m))
        states[i] = path
        r = items[i][0]
        opts = [s.split(': ',1)[1] for s in r[3]] if steps>1 else r[3]
        try:
            query = parse_line(r[2],tuple(x[lines[i][-1]] for x in raw),m['names'],True,constrained=constrained,options=opts)
            predictions[i] = answer(m,path[-1],query,opts)
        except ValueError as exc:
            errors[str(exc)]+=1
    per_slot = states==truth[:,1:]
    exact = per_slot.all(2)
    correct = predictions==np.array([r[-1] for r,g,a in items])
    ix = DISTINCT if steps>1 else np.ones(n,bool)
    assert sum(errors.values())==sum(predictions<0)
    numeric = np.isin(np.array([a for _,_,a in items])[:,:,0],np.arange(8))
    result = dict(initial=initial[ix].mean(),binding=role[ix].mean(),operation=operation[ix].mean(),
        quantity=quantity[ix][numeric[ix]].mean(),action=action[ix].mean(),slots=per_slot[ix].mean(),
        changed=exact[ix][changed[ix]].mean(),all_steps=exact[ix].all(1).mean(),
        final=exact[ix,-1].mean(),copy_final=copy[ix,-1].mean(),accuracy=correct.mean(),
        unhandled=int(sum(predictions<0)),executed=len(memories),simulator_mismatch=mismatch)
    if steps>1:
        result.update(causal_pairs=exact[ix,-1].reshape(-1,2).all(1).mean(),
            all_three=correct.reshape(-1,3).all(1).mean(),both_facts=correct.reshape(-1,3)[:,[0,2]].all(1).mean(),
            both_wordings=correct.reshape(-1,3)[:,:2].all(1).mean(),
            families=dict(zip(FAMILIES[:4],correct.reshape(4,180).mean(1))),
            final_by_family=dict(zip(FAMILIES[:4],exact[ix,-1].reshape(4,120).mean(1))))
    else:
        result.update(group_final=exact.reshape(-1,4).all(1).mean(),active=exact[::2].mean(),
                      passive=exact[1::2].mean(),group_answer=correct.reshape(-1,4).all(1).mean())
    return result,dict(errors=dict(errors),predictions=predictions.tolist(),states=states.tolist()),correct.astype(float),exact[ix,-1].astype(float)


def evaluate():
    audit = read(OUT/'data.json')
    for f,d in read(OUT/'checksums.json').items():
        verify(OUT/f,d)
    prev = read(PARENT/'checksums.json')
    old = evaluation()
    triple = list(triples())
    extra = list(challenge())
    rows = old+[r for r,g,a in extra]
    assert sha256(json.dumps(rows).encode()).hexdigest()==audit['test_sha256']
    routes = read(ROOT/'routes.json')
    assert set(map(int,routes['routes']))=={i for i,r in enumerate(rows) if eligible(r)}==set(range(2600,3320))|set(range(3560,4040))
    def indices(start,n):
        return [[v-audit['train_lines'] for v in routes['routes'][str(i)]] for i in range(start,start+n)]
    indices1,indices2 = indices(2600,720),indices(3560,480)
    for row,idx in zip(triple+extra,indices1+indices2,strict=True):
        assert min(idx)>=0
        assert [routes['text'][i+audit['train_lines']] for i in idx]==row[0][1].splitlines()+[row[0][2]]
    prism = executor()
    metrics,measurements,outputs = {},{},{}
    exploratory = {}
    for key in KEYS:
        runs = {}
        exploratory[key] = {}
        for seed in SEEDS:
            with np.load(OUT/f'{key}-{seed}.npz') as raw:
                scores = [raw[k] for k in ('intent','tags','roles')]
            m,out,a,f = panel(prism,triple,indices1,scores)
            p,challenge_out,_,v = panel(prism,extra,indices2,scores)
            runs[seed] = dict(world=m,payment=p)
            m2,out2,a2,f2 = panel(prism,triple,indices1,scores,True)
            p2,_,_,_ = panel(prism,extra,indices2,scores,True)
            exploratory[key][seed] = dict(world=m2,payment=p2)
            for fallback in KEYS[:2]:
                path = PARENT/(fallback+'-predictions.json')
                verify(path,prev[path.name])
                old_z = read(path)[f'prism-{seed}']
                old_pred = np.argmax(old_z,1)[2600:3320]
                for label,result in [('strict',out),('constrained',out2)]:
                    choices = np.array(result['predictions'])
                    answers = np.where(choices<0,old_pred,choices)==np.array([r[-1] for r,g,a in triple])
                    exploratory[key][seed][label+'_'+fallback] = dict(accuracy=answers.mean(),
                        all_three=answers.reshape(-1,3).all(1).mean(),
                        families=dict(zip(FAMILIES[:4],answers.reshape(4,180).mean(1))))
            outputs[f'{key}-{seed}'] = dict(world=out,payment=challenge_out)
            measurements[key,seed] = (a.reshape(4,60,3).mean(2),f.reshape(4,60,2).mean(2),v.reshape(-1,4).prod(1))
        metrics[key] = dict(runs=runs,mean=means(list(runs.values())))
    for key in KEYS[:2]:
        for suffix in ('predictions','diagnostics'):
            f = key+'-'+suffix+'.json'
            verify(PARENT/f,prev[f])
        pred = read(PARENT/(key+'-predictions.json'))
        diag = read(PARENT/(key+'-diagnostics.json'))
        for mode in ('plain','prism'):
            runs = {}
            for seed in SEEDS:
                name = mode+'-'+str(seed)
                correct = np.argmax(pred[name],1)[2600:]==np.array([r[4] for r in old[2600:]])
                slots = np.asarray(diag[name]['slots'])[DISTINCT,-1]
                exact = (slots==np.array([s[-1] for _,s,_ in triple])[DISTINCT]).all(1)
                syn = correct[:720].reshape(4,60,3).mean(2)
                real = correct[720:].reshape(2,120).mean(1)
                runs[seed] = dict(macro=np.mean([*syn.mean(1),*real]),accuracy=syn.mean(),final=exact.mean(),
                                  external=real.mean(),all_three=correct[:720].reshape(-1,3).all(1).mean())
                measurements[key+'_'+mode,seed] = (syn,exact.reshape(4,60,2).mean(2),None)
            metrics[key+'_'+mode] = dict(runs=runs,mean=means(list(runs.values())))
        for enc in (key,'ettin'):
            macros = [np.mean([*measurements[enc,seed][0].mean(1),*[metrics[key+'_prism']['runs'][seed]['external']]*2])
                      for seed in SEEDS]
            metrics[enc].setdefault('with_fallback',{})[key] = dict(mean=np.mean(macros),seeds=macros)
    contrasts = {}
    for key in ('base','know'):
        for new,oldkey in ((key,key+'_prism'),(key,key+'_plain'),('ettin',key+'_prism'),('ettin',key)):
            def diff(j):
                return np.mean([measurements[new,s][j]-measurements[oldkey,s][j] for s in SEEDS],axis=0)
            contrasts[new+'-'+oldkey] = dict(accuracy=ci(diff(0)),final=ci(diff(1)))
            if oldkey==key:
                contrasts[new+'-'+oldkey]['payment_group'] = ci([diff(2)])
    (OUT/'exploratory.json').write_text(json.dumps({k:dict(runs=runs,mean=means(list(runs.values())))
        for k,runs in exploratory.items()},indent=2,allow_nan=False))
    (OUT/'metrics.json').write_text(json.dumps(dict(metrics=metrics,contrasts=contrasts),indent=2,allow_nan=False))
    (OUT/'predictions.json').write_text(json.dumps(outputs))


if __name__=='__main__':
    evaluate()
