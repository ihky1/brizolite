"""Post-hoc confusion on the two conditional instructions of each new conditional case."""
from collections import Counter
import numpy as np
from experiments.ray184_data import OUT, ROOT, fixtures, SEEDS, json, OPS, words
from experiments.ray182_predict import parse_line


def run():
    report = {}
    routes = json.loads((ROOT/'routes.json').read_text())['robust']
    offset = json.loads((OUT/'data.json').read_text())['train_lines']
    for key in ('base','know','ettin'):
        counts = Counter()
        for seed in SEEDS:
            with np.load(OUT/f'{key}-{seed}.npz') as raw:
                scores = [raw[k] for k in ('intent','tags','roles')]
            for i,(r,_,acts) in enumerate(fixtures()):
                if not 160<=i<320:
                    continue
                lines = r[1].splitlines()
                names = words(lines[0])[1::2]
                for j in (1,4):
                    values = tuple(v[routes[i][j]-offset] for v in scores)
                    try:
                        op,x,y = parse_line(lines[j],values,names,constrained=True)
                    except ValueError:
                        counts['unhandled']+=1
                        continue
                    counts[OPS[op][0]+('-correct_roles' if (x,y)==acts[j-1][1:] else '-other_roles')]+=1
        report[key] = dict(counts)
    (OUT/'conditional.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    run()
