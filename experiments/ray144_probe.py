"""Exploratory equal-weight mixture. Two adapters, four sequences, no fitting."""
from experiments.ray144_eval import OUT,ROOT,read,np,json,softmax,score,difference


def main():
    cases = sum([read(ROOT.parent/f'ray{i}'/'external.json') for i in [144,143,142,141]],[])
    pred = read(OUT/'predictions.json')
    result = {}
    for key,s in [('fresh',slice(320)),('history',slice(320,None))]:
        panel = cases[s]
        a,b = [[softmax(np.asarray(v[:len(r[3])])) for r,v in zip(panel,pred[name][s],strict=True)]
               for name in ('nova144','adapted_letters')]
        mean = [(x+y)/2 for x,y in zip(a,b,strict=True)]
        stats,hit = score(panel,mean,np.array([p.argmax() for p in mean]))
        _,base = score(panel,a,np.array([p.argmax() for p in a]))
        stats['vs_unified'] = difference(hit,base)
        result[key] = stats
    print(result)
    (OUT/'probe.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
