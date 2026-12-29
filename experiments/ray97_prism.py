"""Matched two-step action plans, paired on the same initial world."""
import json
from random import Random
import numpy as np
import torch
from safetensors.torch import load_file
from experiments.prism07_demo import Prism, ROOT
from experiments.prism07_data import FRESH,command,sample_action,step
from experiments.prism07_model import Dynamics,features,constrained
from experiments.ray97_eval import new_rules
from experiments.ray_v97 import CKPT,SEEDS,ARMS,evaluate
from experiments.ray_v96 import Abstract


def scenes(n=512):
    r = Random(9707)
    for _ in range(n):
        names = r.sample(FRESH,4)
        start = tuple(r.randrange(8) for _ in names)
        for _ in range(3):
            s = start
            states,actions,texts = [],[],[]
            for _ in range(2):
                act = sample_action(r,4)
                actions.append(act)
                texts.append(command(r,names,act,held=True).text)
                s = step(s,act)
                states.append(s)
            yield names,start,actions,texts,states


def rank_bits(states):
    # Stable descending order, earlier index wins ties.
    return 1<<np.argsort(np.argsort(-states,axis=-1,kind="stable"),axis=-1)


def planning(states,rules,valid,target):
    # Invalid forecasts have no set rank bits.
    choices = (states[:,None,:,:]&np.array(rules)[None,:,None,None])!=0
    return ((choices.argmax(2)==target)&valid).sum((1,2))


def score(pred,gold,starts,valid):
    exact = (pred==gold).all(2)&valid
    changed = (gold[:,-1]!=starts).any(1)
    pairs = np.arange(len(gold)).reshape(-1,3)[:,:2]
    distinct = (gold[pairs[:,0],-1]!=gold[pairs[:,1],-1]).any(1)
    return dict(final=float(exact[:,-1].mean()),all_steps=float(exact.all(1).mean()),
                changed_n=int(changed.sum()),changed=float(exact[changed,-1].mean()),
                causal_n=int(distinct.sum()),causal=float(exact[pairs[distinct],-1].all(1).mean()))


@torch.inference_mode()
def worlds(binder=None, jepa_path=None):
    rows = list(scenes())
    starts = np.array([s for _,s,*_ in rows])
    truth = np.array([r[-1] for r in rows])
    actions = np.array([r[2] for r in rows])
    binder = binder or Prism()
    raw = []
    commands = [(names,t) for names,_,_,texts,_ in rows for t in texts]
    for i in range(0,len(commands),64):
        group = commands[i:i+64]
        op,ptr = binder.binder(*features([t for _,t in group],binder.encoder,binder.vocab,"cpu"))
        for (names,t),k,p in zip(group,op.argmax(-1).tolist(),ptr.tolist()):
            raw.append(constrained(names,t,k,p))
    valid = np.array([p is not None for p in raw]).reshape(-1,2)
    decoded = np.array([p or (4,0,0) for p in raw]).reshape(-1,2,3)
    report = dict(scenes=len(rows)//3,plans=len(rows),commands=len(raw),invalid=int((~valid).sum()),
                  binding=float(((decoded==actions).all(2)&valid).mean()))
    outputs = {"oracle":rank_bits(truth[:,-1]),"copy":rank_bits(starts)}
    report["copy"] = score(np.stack([starts,starts],1),truth,starts,np.ones_like(valid))
    for arm in ("ce","jepa"):
        weights = load_file(jepa_path if arm=="jepa" and jepa_path else ROOT/f"{arm}.safetensors")
        model = Dynamics(arm,weights["bank"]).eval()
        model.load_state_dict(weights)
        for kind,acts,ok in (("raw",decoded,valid),("gold",actions,np.ones_like(valid))):
            mask = np.logical_and.accumulate(ok,axis=1)
            _,states = model(torch.tensor(starts),torch.tensor(acts),hard=True)
            pred = states.argmax(-1).numpy()
            report[arm+"_"+kind] = score(pred,truth,starts,mask)
            outputs[arm+"_"+kind] = rank_bits(pred[:,-1])*mask[:,-1,None]
    return report,{k:v.reshape(-1,3,4) for k,v in outputs.items()}


def main():
    torch.set_num_threads(3)
    report,outputs = worlds()
    gold = [evaluate(p) for q,p in new_rules()]
    correct = (outputs["oracle"][:,None,:,:]&np.array(gold)[None,:,None,None])!=0
    valid = correct.sum(2)==1
    target = correct.argmax(2)
    report.update(decisions=int(valid.sum()),eligible=int(valid.any((1,2)).sum()),
                  first=float((target[valid]==0).mean()))
    queries = {"reference":[gold]}
    for arm in ("abstract","no_kd"):
        queries["v96_"+arm] = [[m for m,_ in Abstract(arm,seed).restore(seed).infer(
            [q for q,p in new_rules()])] for seed in SEEDS]
    if (CKPT/"predictions.json").is_file():
        pred = json.loads((CKPT/"predictions.json").read_text())
        queries.update({arm:[s["medals"]["masks"] for s in pred[arm]] for arm in ARMS})
    idx = np.random.default_rng(97).integers(len(target),size=(5000,len(target)))
    report["selection"] = {}
    report["same_ce_jepa_forecast_ranks"] = bool(np.array_equal(outputs["ce_raw"],outputs["jepa_raw"]))
    for key,sets in queries.items():
        counts = {name:np.mean([planning(states,rules,valid,target) for rules in sets],axis=0)
                  for name,states in outputs.items()}
        result = {k:float(v.sum()/valid.sum()) for k,v in counts.items()}
        diff = counts["jepa_raw"]-counts["ce_raw"]
        draws = diff[idx].sum(1)/valid.sum((1,2))[idx].sum(1)
        result["jepa_minus_ce_ci"] = np.percentile(draws,[2.5,97.5]).tolist()
        report["selection"][key] = result
    assert report["selection"]["reference"]["oracle"]==1
    CKPT.mkdir(exist_ok=True,parents=True)
    (CKPT/"prism.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
