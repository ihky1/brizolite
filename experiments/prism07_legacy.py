"""Evaluate the shared four-object, four-action v0.6 interface on CPU."""
import json
import torch

from experiments.prism03_data import WORLDS,command
from experiments.prism05_data import NEW_WORLDS,examples,trace
from experiments.prism07_demo import ROOT,Prism
from experiments.prism07_model import features,resolve,constrained
from experiments.vprism07 import simulate,MODES,ARMS


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    rows = [r for w in NEW_WORLDS for r in examples(w,4)]
    texts = [command(w,a) for w,_,p in rows for a in p]
    target = torch.tensor([trace(s,p) for _,s,p in rows])
    initial = torch.tensor([s for _,s,_ in rows])
    names = [WORLDS[w][1].split() for w,_,p in rows for _ in p]
    result = {}
    for mode in MODES:
        model = Prism(mode)
        actions = {"raw":[],"mask":[]}
        for i in range(0,len(texts),128):
            ts = texts[i:i+128]
            op,ptr = model.binder(*features(ts,model.encoder,model.vocab,"cpu"))
            for keys,text,k,scores in zip(names[i:i+128],ts,op.argmax(-1).tolist(),ptr):
                actions["raw"].append(resolve(keys,text,[k,*scores.argmax(-1).tolist()]))
                actions["mask"].append(constrained(keys,text,k,scores.tolist()))
        for arm in ARMS:
            world = Prism("linear",arm).world
            for name,acts in actions.items():
                ok = torch.tensor([a is not None for a in acts]).view(-1,4).all(1)
                pred = simulate(world,initial,torch.tensor([a or (4,0,0) for a in acts]).view(-1,4,3))
                result[f"{mode}-{arm}-{name}"] = int((ok&(pred[:,-1]==target[:,-1]).all(1)).sum())
    print(result)
    (ROOT/"legacy.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
