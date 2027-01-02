"""Paired replay, using identical hidden features and frozen Prism throughout."""
from experiments.ray184_data import OUT, ROOT, SEEDS, FAMILIES, panels, sha256, json
from experiments.ray184_predict import gate, parse_line, answer, execute
from experiments.ray183_predict import confidence, executor, verify, np, torch
from experiments.ray182_predict import header, symbolic
from experiments.ray182_eval import panel, ci, means, read, valid_pair


def probe(prism,items,indices,raw,constrained):
    cycle = indices.shape[1]==3
    truth = np.array([s for r,s,a in items])
    if cycle:
        truth = truth[:,[0,-1]]
    n,length = truth.shape[:2]
    memory = {}
    guesses = np.full(n,-1)
    states = np.full_like(truth[:,1:],-1)
    binding = np.zeros((n,length-1),bool)
    action = np.zeros_like(binding)
    initial = np.zeros(n,bool)
    for i,((r,s,acts),idx) in enumerate(zip(items,indices,strict=True)):
        lines = r[1].splitlines()
        try:
            names,values = header(lines[0],tuple(v[idx[0]] for v in raw))
        except ValueError:
            continue
        initial[i] = names==[t.split('=')[0] for t in lines[0].split(': ')[1].split(', ')] and values==list(s[0])
        predicted = []
        for j,t in enumerate(lines[1:]):
            try:
                p = parse_line(t,tuple(v[idx[j+1]] for v in raw),names,constrained=constrained)
            except ValueError:
                continue
            predicted.append(p)
            if not cycle:
                binding[i,j] = valid_pair(p,acts[j])
                action[i,j] = binding[i,j] and p[0]==acts[j][0]
        if len(predicted)==length-1:
            memory[i] = dict(names=names,initial=values,actions=predicted)
    mismatch = 0
    for i,path in zip(memory,execute(prism,list(memory.values())),strict=True):
        m = memory[i]
        mismatch += path!=symbolic(m)
        states[i] = path
        r = items[i][0]
        try:
            q = parse_line(r[2],tuple(v[indices[i,-1]] for v in raw),m['names'],True,
                           constrained=constrained,options=r[3])
            guesses[i] = answer(m,path[-1],q,r[3])
        except ValueError:
            pass
    exact = (states==truth[:,1:]).all(2)
    hit = guesses==np.array([r[-1] for r,_,_ in items])
    changed = (truth[:,1:]!=truth[:,:-1]).any(2)
    result = dict(final=exact[:,-1].mean(),accuracy=hit.mean(),initial=initial.mean(),
                  paired=exact[:,-1].reshape(-1,2).all(1).mean(),both_answers=hit.reshape(-1,2).all(1).mean(),
                  unhandled=int(sum(guesses<0)),executed=len(memory),simulator_mismatch=int(mismatch),
                  copy_final=(truth[:,0]==truth[:,-1]).all(1).mean(),changed=exact[changed].mean())
    if not cycle:
        differs = (truth[::2,-1]!=truth[1::2,-1]).any(1)
        pair_hits = exact[:,-1].reshape(-1,2).all(1)
        result.update(distinct_pairs=pair_hits[differs].mean(),same_pairs=pair_hits[~differs].mean(),
                      binding=binding.mean(),action=action.mean(),all_steps=exact.all(1).mean(),
                      decomposed_cycle=exact[320:,1].mean(),
                      families=dict(zip(FAMILIES,exact[:,-1].reshape(3,80,2).all(2).mean(1))))
    return result,dict(predictions=guesses.tolist(),states=states.tolist()),hit,exact[:,-1]


def evaluate():
    torch.set_num_threads(1)
    data = panels()
    audit = read(OUT/'data.json')
    assert sha256(json.dumps(data).encode()).hexdigest()==audit['test_sha256']
    for name,digest in read(OUT/'checksums.json').items():
        verify(OUT/name,digest)
    routes = {k:np.array(v)-audit['train_lines'] for k,v in read(ROOT/'routes.json').items()}
    index = {}
    for key,items in data.items():
        expected = [[index.setdefault(t,len(index)) for t in r[1].splitlines()+[r[2]]] for r,_,_ in items]
        assert np.array_equal(expected,routes[key])
    assert len(index)==audit['total_lines']-audit['train_lines']
    prism = executor()
    metrics,outputs,paired,strict = {},{},{},{}
    for seed in SEEDS:
        for prefix in ('','prior-'):
            raw,masks = {},{}
            for key in ('ettin','base','know'):
                with np.load(OUT/f'{prefix}{key}-{seed}.npz') as f:
                    raw[key] = [f[k] for k in ('intent','tags','roles')]
            fixed = confidence(raw['ettin'])<.90
            for key in ('base','know'):
                masks['hybrid-'+key] = fixed if prefix else gate(key,seed)(raw['ettin'])
                if not prefix:
                    masks['fixed-'+key] = fixed
            for key,mask in masks.items():
                raw[key] = [np.where(mask.reshape((-1,)+(1,)*(x.ndim-1)),y,x)
                            for x,y in zip(raw['ettin'],raw[key.split('-')[1]])]
            for key,logits in raw.items():
                name = prefix+key
                scores = metrics.setdefault(name,{})[seed] = {}
                results = outputs[f'{name}-{seed}'] = {}
                for task,items in data.items():
                    idx = routes[task]
                    fn = probe if task in ('robust','unseen') else panel
                    m,out,c,f = fn(prism,items,idx,logits,True)
                    strict.setdefault(name,{}).setdefault(seed,{})[task] = fn(prism,items,idx,logits,False)[0]
                    results[task] = out
                    scores[task] = m
                    if key in masks:
                        selected = masks[key][idx]
                        m.update(large_lines=selected.mean(),large_calls=selected.any(1).mean())
                    if task=='world':
                        arrays = dict(accuracy=c.reshape(4,60,3).mean(2),final=f.reshape(4,60,2).mean(2))
                    else:
                        n = 3 if task in ('fresh','robust') else 1
                        size = 2 if fn==probe else 4
                        arrays = dict(accuracy=c.reshape(n,-1,size).mean(2),final=f.reshape(n,-1,size).mean(2),
                                      paired=f.reshape(n,-1,size).prod(2))
                    for metric,v in arrays.items():
                        paired.setdefault(name,{}).setdefault(task+'_'+metric,[]).append(v)
    contrasts = {}
    for key in ('ettin','base','know','hybrid-base','hybrid-know'):
        controls = ['prior-'+key]
        if key.startswith('hybrid'):
            controls += ['ettin',key.split('-')[1],key.replace('hybrid','fixed')]
        for ctrl in controls:
            contrasts[key+' vs '+ctrl] = {m:ci(np.mean(np.array(v,dtype=float)-paired[ctrl][m],axis=0))
                for m,v in paired[key].items()}
    def summary(d):
        return {k:dict(runs=v,mean=means(list(v.values()))) for k,v in d.items()}
    (OUT/'strict.json').write_text(json.dumps(summary(strict),indent=2,allow_nan=False))
    (OUT/'metrics.json').write_text(json.dumps(dict(metrics=summary(metrics),contrasts=contrasts),indent=2,allow_nan=False))
    (OUT/'predictions.json').write_text(json.dumps(outputs,allow_nan=False))


if __name__=='__main__':
    evaluate()
