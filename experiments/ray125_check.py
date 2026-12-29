"""Audit source reuse and out-of-length persistence without additional training."""
from hashlib import sha256
import json
from random import Random
from safetensors.torch import load_file
from transformers import AutoTokenizer
from experiments.ray125_data import BASE,OUT,TASKS,ROOT,select
from experiments.ray125_memory import World,SlotWriter


def main():
    rows = json.loads((ROOT/'local.json').read_text())
    manifest = json.loads((OUT/'data.json').read_text())
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    overlap = {}
    predictions = {k:json.loads((OUT/(k+'.json')).read_text()) for k in ('parent','specialist','jev')}
    for index,task in enumerate(TASKS):
        test = [(d,q) for d,q,y in rows[task]]
        train = [(d,q) for d,q,y in select(tok,task,True,test)]
        assert sha256(json.dumps(train).encode()).hexdigest()==manifest[task+'_train']['digest']
        overlap[task] = dict(pairs=len(set(test)&set(train)),
            documents=len({d for d,q in test}&{d for d,q in train}),
            questions=len({q for d,q in test}&{q for d,q in train}))
        docs = {d for d,q in train}
        questions = {q for d,q in train}
        keep = [i for i,(d,q) in enumerate(test) if d not in docs and (task=='bank' or q not in questions)]
        if task in ('bank','science'):
            keep = [i for i in keep if (i^1) in keep]
        clean = dict(n=len(keep),positives=sum(rows[task][i][2] for i in keep))
        for k,r in predictions.items():
            decisions = [v>.5 for v in r['p'][160*index:160*(index+1)]] if k=='jev' else [v>0 for v in r[task]]
            clean[k] = sum(decisions[i]==rows[task][i][2] for i in keep)
        overlap[task]['strict'] = clean
    writer = SlotWriter()
    writer.load_state_dict(load_file(OUT/'writer.safetensors'))
    checks = {}
    for slots,article,norm in [(4,False,False),(8,False,False),(8,True,False),(8,True,True)]:
        checks[f'{slots}_{article}_{norm}'] = stress(writer,slots,article,norm)
    report = dict(overlap=overlap,stress=checks)
    print(report)
    (OUT/'checks.json').write_text(json.dumps(report,indent=2))


def stress(writer,slots,article,norm):
    rng = Random(125)
    names = 'comet orbit star rover moon cosmos nova solar'.split()[:slots]
    good = 0
    exact = 0
    for _ in range(100):
        state = {n:rng.randrange(2) for n in names}
        session = World(writer,names,list(state.values()))
        passed = True
        for step in range(100):
            n = rng.choice(names)
            state[n] = rng.randrange(2)
            result = session.apply('Please '+('restore' if state[n] else 'withdraw')+(' the ' if article else ' ')+n+' now',normalize=norm)
            good += int(result==state)
            passed = passed and result==state
        exact += int(passed)
    return dict(correct=good,complete=exact)


if __name__=='__main__':
    main()
