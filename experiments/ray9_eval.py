"""One row retains all rules and all people from a scene during bootstrap."""
import json
from hashlib import sha256
from random import Random
import numpy as np
import torch

from experiments.ray84_data import scene, MASKS,TEMPLATES,ORD,HELD
from experiments.ray9_data import parse,pack,training
from experiments.ray_v9 import ARMS,SEEDS,Decision,CKPT
from experiments.ray8_eval import binary


def scenarios():
    r = Random(8401)
    for _ in range(200):
        doc,names,ranks = scene(r,True)
        values = parse(doc)[1]
        higher = "Scores: "+", ".join(f"{n} {v+50}" for n,v in zip(names,values))
        reverse = "Scores: "+", ".join(reversed(doc[8:].split(", ")))
        for text in [doc,higher,reverse]:
            for mask,templates in zip(MASKS,TEMPLATES):
                for q in templates:
                    yield text,q,[int(k in mask) for k in (ranks[::-1] if text==reverse else ranks)]
        for i,word in enumerate(ORD,1):
            for q in (f"finish {word}",f"take {word} place"):
                yield doc,q,[int(k==i) for k in ranks]
        for text,answer in ((doc,0),(higher,1)):
            yield text,"score more than 30 points",[answer]*4


@torch.inference_mode()
def predict(net,inputs):
    result = []
    for ids,v,y in inputs:
        result.append(net(torch.from_numpy(ids),torch.from_numpy(v)).sigmoid().numpy())
    return np.vstack(result).reshape(-1,34,4)


def metrics(p,y):
    correct = (p>=.5)==y
    main = correct[:,:8].reshape(-1,4,2,4)
    out = dict(primary=main.mean((1,2,3)),exact=main.all(3).mean((1,2)),
               paired=main.all(2).mean((1,2)),flip=(main[:,:,0]!=main[:,:,1]).mean((1,2)),
               familiar=correct[:,24:32:2].mean((1,2)),wording=correct[:,25:32:2].mean((1,2)),
               shifted=correct[:,8:16].mean((1,2)),
               consistent=(correct[:,:8]==correct[:,16:24,::-1]).all(2).mean(1),
               count=((p[:,:8]>=.5).sum(2)==2).mean(1),
               threshold=correct[:,32:].mean((1,2)),threshold_both=correct[:,32:].all(1).mean(1))
    out.update({k:main[:,i].mean((1,2)) for i,k in enumerate(HELD)})
    return out


def main():
    torch.set_num_threads(4)
    rows = list(scenarios())
    train = {(d,q) for d,q,y in training()}
    assert not train.intersection((d,q) for d,q,y in rows)
    report = dict(unique_training_groups=len(train),unhandled=0,overlap=0,arms={},paired={},weights={})
    raw = {}
    for arm in ARMS:
        net = Decision(arm)
        batches = [pack(net.tok,rows[i:i+128],arm) for i in range(0,len(rows),128)]
        y = np.vstack([v[2] for v in batches]).reshape(-1,34,4).astype(bool)
        stats = {}
        scores = []
        for seed in SEEDS:
            net.restore(seed)
            path = CKPT/f"{arm}-{seed}.safetensors"
            report["weights"][path.name] = sha256(path.read_bytes()).hexdigest()
            p = predict(net,batches)
            m = metrics(p,y)
            scores.append(m)
            stats[seed] = {k:float(v.mean()) for k,v in m.items()}
            stats[seed]["calibration"] = binary(p[:,:8].astype(float).flatten(),y[:,:8].flatten())
            print(arm,seed,stats[seed]["primary"],stats[seed]["exact"],flush=True)
        raw[arm] = {k:np.mean([s[k] for s in scores],axis=0) for k in scores[0]}
        report["arms"][arm] = dict(seeds=stats,mean={k:float(v.mean()) for k,v in raw[arm].items()},
            calibration={k:float(np.mean([s["calibration"][k] for s in stats.values()]))
                         for k in stats[17]["calibration"]})
    idx = np.random.default_rng(90).integers(200,size=(5000,200))
    for k,v in raw["executor"].items():
        diff = v-raw["joint"][k]
        report["paired"][k] = [float(diff.mean()),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist()]
    (CKPT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
