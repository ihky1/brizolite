"""Exploratory local intervention. Same answer choices, one changed relation."""
import json
from pathlib import Path
import torch
from experiments.ray15_predict import Decision
from experiments.ray15_format import compatibility,direct


def pairs():
    names = [('Amy','Ben'),('Lee','Sam'),('Sara','Alex'),('Raj','Tom'),('Eva','Max'),
             ('Rose','Kim'),('Leo','Mia'),('Ana','Joel'),('Tara','Noah'),('Ian','Omar')]
    templates = [
        ('transfer','{b} handed the only key to {a}.','Who has the key now?','{answer} now has the key.'),
        ('negation','{a} was invited but {b} was not.','Who was invited?','{answer} was invited.'),
        ('order','{b} finished after {a}.','Who finished first?','{answer} finished first.'),
        ('assignment','{a} took the train and {b} took the bus.','Who took the train?','{answer} took the train.')]
    for name,text,q,claim in templates:
        for i,opts in enumerate(names):
            for y in (i%2,1-i%2):
                yield name,text.format(a=opts[y],b=opts[1-y]),q,claim,opts,y


def main():
    torch.set_num_threads(4)
    model = Decision()
    rows = list(pairs())
    report = {}
    for variant in ('direct','generic','filled'):
        prompts = []
        for name,d,q,claim,opts,y in rows:
            if variant=='direct':
                prompts.append(direct(d,q,opts))
            else:
                prompts.extend(compatibility(d,claim if variant=='filled' else q,o) for o in opts)
        mode = 'direct' if variant=='direct' else 'compat'
        z = torch.cat([model._scores(prompts[i:i+8],mode) for i in range(0,len(prompts),8)])
        z = z.reshape(len(rows),-1)[:,:2]
        picks = z.argmax(1)
        hits = picks==torch.tensor([r[-1] for r in rows])
        both = hits.view(-1,2).all(1)
        report[variant] = dict(correct=int(hits.sum()),both=int(both.sum()),
            flips=int((picks[::2]!=picks[1::2]).sum()),by_task_both={
                rows[i][0]:int(both[i//2:i//2+10].sum()) for i in range(0,len(rows),20)})
    _,d,q,claim,opts,_ = rows[0]
    a = model.choose(d,claim,opts)
    b = model.choose(d,claim,opts[::-1])
    assert abs(a[0]-b[1])<1e-4
    assert (model.verify(d,claim,opts[0])>model.verify(d,claim,opts[1]))==(a[0]>a[1])
    print(report)
    Path('checkpoints/ray-v15/pairs.json').write_text(json.dumps(dict(n_pairs=40,results=report),indent=2))


if __name__=='__main__':
    main()
