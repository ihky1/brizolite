"""Exploratory after the primary comparison. Query each person in the same scene."""
from collections import Counter
import json
import numpy as np
import torch

from experiments.ray83_eval import fresh, score, Semantic, Preserved, CKPT, SEEDS


def probes():
    for family,doc,q,_ in fresh():
        if family!="runner_up":
            continue
        items = [item.split() for item in doc.removeprefix("Scores: ").split(", ")]
        people = [name for name,n in sorted(items,key=lambda pair:-int(pair[1]))]
        subject, = [name for name in people if name in q.split() or name+"'s?" in q.split()]
        for name in people:
            yield doc,q.replace(subject,name)


def main():
    torch.set_num_threads(3)
    pairs = list(probes())
    assert len(pairs)==1600
    report = {}
    for arm,cls in (("v82",Preserved),("v83",Semantic)):
        raw = np.stack([score(cls().restore(seed),pairs).numpy().reshape(200,2,4) for seed in SEEDS])
        yes = raw>=0
        report[arm] = dict(yes_by_wording_rank=yes.mean((0,1)).tolist(),
                           top_by_rank=(np.bincount(raw.argmax(-1).ravel(),minlength=4)/1200).tolist(),
                           exactly_second_only=float((yes==[False,True,False,False]).all(-1).mean()),
                           count_yes=dict(Counter(yes.sum(-1).ravel().tolist())))
    print(report)
    (CKPT/"diagnosis.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
