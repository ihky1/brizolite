"""Replay frozen and new heads, including the line-level cascade."""
from experiments.ray183_data import OUT, ROOT, SEEDS, DOMAINS, panels, sha256, json
from experiments.ray183_predict import confidence, executor, verify, np, torch
from experiments.ray182_eval import panel, ci, means, read, parse_line, answer, words


def gold_readout(items,indices,raw):
    """Isolate query comprehension by supplying true names and states."""
    hits = []
    for (row,path,acts),idx in zip(items,indices,strict=True):
        names = [w for w in words(row[1].splitlines()[0]) if w[0].isupper()][-4:]
        opts = [s.split(': ',1)[1] for s in row[3]] if len(acts)>1 else row[3]
        try:
            q = parse_line(row[2],tuple(x[idx[-1]] for x in raw),names,True)
            y = answer(dict(names=names,initial=path[0]),list(path[-1]),q,opts)
        except ValueError:
            y = -1
        hits.append(y==row[-1])
    return np.array(hits)


def evaluate():
    torch.set_num_threads(1)
    data = panels()
    audit = read(OUT/'data.json')
    assert sha256(json.dumps(data).encode()).hexdigest()==audit['test_sha256']
    for name,digest in read(OUT/'checksums.json').items():
        verify(OUT/name,digest)
    routes = {k:np.array(v)-audit['train_lines'] for k,v in read(ROOT/'routes.json').items()}
    # Reconstruct the packed order independently so stale routes cannot silently score.
    index = {}
    for key,items in data.items():
        expected = [[index.setdefault(t,len(index)) for t in r[1].splitlines()+[r[2]]] for r,_,_ in items]
        assert np.array_equal(expected,routes[key])
    assert len(index)==audit['total_lines']-audit['train_lines']
    prism = executor()
    metrics,outputs,paired,typed = {},{},{},{}
    for seed in SEEDS:
        raw = {}
        for prefix in ('','prior-'):
            for key in ('ettin','base','know'):
                with np.load(OUT/f'{prefix}{key}-{seed}.npz') as f:
                    raw[prefix+key] = [f[k] for k in ('intent','tags','roles')]
            mask = confidence(raw[prefix+'ettin'])<.90
            for key in ('base','know'):
                raw[prefix+'hybrid-'+key] = [np.where(mask.reshape((-1,)+(1,)*(x.ndim-1)),y,x)
                    for x,y in zip(raw[prefix+'ettin'],raw[prefix+key])]
            for key in ('ettin','base','know','hybrid-base','hybrid-know'):
                name = prefix+key
                runs = metrics.setdefault(name,{})
                scores = runs[seed] = {}
                results = outputs[f'{name}-{seed}'] = {}
                for task,items in data.items():
                    idx = routes[task]
                    m,out,c,f = panel(prism,items,idx,raw[name])
                    # Post-hoc control using the existing 18.2 structural decoder.
                    typed.setdefault(name,{}).setdefault(seed,{})[task] = panel(
                        prism,items,idx,raw[name],constrained=True)[0]
                    results[task] = out
                    oracle = gold_readout(items,idx,raw[name])
                    m['gold_state_answer'] = oracle.mean()
                    if task=='world':
                        m['gold_state_sum'] = oracle[360:540].mean()
                    else:
                        y = np.array(out['predictions']).reshape(-1,2)
                        m['voice_disagreement'] = (y[:,0]!=y[:,1]).mean()
                        m['both_voices'] = c.reshape(-1,2).prod(1).mean()
                    scores[task] = m
                    if key.startswith('hybrid'):
                        m.update(large_lines=mask[idx].mean(),large_calls=mask[idx].any(1).mean())
                    if task=='world':
                        arrays = dict(accuracy=c.reshape(4,60,3).mean(2),final=f.reshape(4,60,2).mean(2))
                    else:
                        n = 3 if task=='fresh' else 1
                        arrays = dict(accuracy=c.reshape(n,-1,4).mean(2),final=f.reshape(n,-1,4).mean(2),
                                      group_final=f.reshape(n,-1,4).prod(2))
                        if task=='fresh':
                            m['domains'] = dict(zip(DOMAINS,arrays['group_final'].mean(1)))
                    for metric,v in arrays.items():
                        paired.setdefault(name,{}).setdefault(task+'_'+metric,[]).append(v)
    contrasts = {}
    for key in ('ettin','base','know','hybrid-base','hybrid-know'):
        controls = ['prior-'+key]
        if key.startswith('hybrid'):
            controls += ['ettin',key.split('-')[1]]
        for ctrl in controls:
            contrasts[key+' vs '+ctrl] = {m:ci(np.mean(np.array(v)-paired[ctrl][m],axis=0))
                for m,v in paired[key].items()}
    summary = {k:dict(runs=runs,mean=means(list(runs.values()))) for k,runs in metrics.items()}
    (OUT/'typed.json').write_text(json.dumps({k:dict(runs=v,mean=means(list(v.values())))
        for k,v in typed.items()},indent=2,allow_nan=False))
    (OUT/'metrics.json').write_text(json.dumps(dict(metrics=summary,contrasts=contrasts),indent=2,allow_nan=False))
    (OUT/'predictions.json').write_text(json.dumps(outputs,allow_nan=False))


if __name__=='__main__':
    evaluate()
