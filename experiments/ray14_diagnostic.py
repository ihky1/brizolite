"""Post hoc error analysis on the two generated families."""
from experiments.ray14_data import ROOT, OUT, read, novel, Random, ZipFile, np, LIMIT, Counter, candidates, encode, BASE, json


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    local = read(ROOT/'local.json')
    inv = np.argsort(local['order'])
    logits = {k:np.asarray(p)[inv] for k,p in read(OUT/'predictions.json').items()}
    with ZipFile(ROOT/'tokens.zip') as z:
        blind = np.frombuffer(z.read('blind.bin'),'<i4').reshape(-1,LIMIT)[inv]
    results = {k:dict(ring=Counter(),two_hops=Counter()) for k in logits}
    rng = Random(14)
    rows = list(novel(rng))
    seen = set()
    offset = j = 0
    for task in ('ring','two_hops'):
        for family,(d,q,opts,y) in rows:
            if task!=family or (d,q) in seen:
                continue
            seen.add((d,q))
            ids = rng.sample(range(len(opts)),len(opts))
            assert local['labels'][j]==[task,len(ids),ids.index(y)]
            tokens = encode(tok,candidates(d,q,[opts[i] for i in ids]))
            for i,t in enumerate(tokens):
                assert np.array_equal(t,blind[offset+i,:len(t)])
            for name,z in logits.items():
                answer = opts[ids[z[offset:offset+len(ids)].argmax()]]
                if task=='ring':
                    circle = d.split(': ')[1].split(', ')
                    category = 'offset_from_target_'+str((circle.index(answer)-circle.index(opts[y]))%5)
                else:
                    start = q[-2]
                    links = [e.split(' to ') for e in d.split(': ')[1].split(', ')]
                    if answer==opts[y]:
                        category = 'correct'
                    elif [answer,start] in links:
                        category = 'incoming'
                    elif [answer,opts[y]] in links:
                        category = 'first_step'
                    else:
                        category = 'dead_end'
                results[name][task][category]+=1
            j+=1
            offset+=len(ids)
    print(results)
    (OUT/'diagnostic.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
