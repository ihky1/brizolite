"""Post hoc paired scoring requires known opposite questions, never gold answers."""
import json
import numpy as np
from experiments.ray13_eval import read, ROOT, OUT, decode


def contrast(p):
    p = np.asarray(p).reshape(-1,4)
    gap = p[:,:2]-p[:,2:]
    # Keep the original prediction for tied scores.
    return np.where(np.tile(gap==0,(1,2)),p>.5,np.column_stack([gap>0,gap<0]))


def main():
    y = np.array([g[2] for g in read(ROOT/'local.json')[:160]],bool)
    scores = decode()
    scores['jev'] = np.array(read(OUT/'jev.json')['p'])
    result = {}
    for name,p in scores.items():
        if name.endswith('_sign'):
            continue
        p = p[:640].reshape(-1,4)
        hit = contrast(p)==y
        result[name] = dict(correct=int(hit.sum()),exact=int(hit.all(1).sum()),
            ties=int((p[:,:2]==p[:,2:]).sum()),unchanged=int(((p[:,:2]>.5)==(p[:,2:]>.5)).sum()))
    a = scores['separate'][:640].reshape(-1,4)
    direction = scores['separate_sign'][:640].reshape(-1,4)>.5
    corrected = ((a>.5)^(direction!=np.array([False,False,True,True])))==y
    result['oracle_histogram'] = np.bincount(corrected.sum(1),minlength=5).tolist()
    print(result)
    (OUT/'pairs.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
