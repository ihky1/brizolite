"""Exploratory: did we bind the right ranks, then invert the decision?"""
import json
import torch
from experiments.ray96_data import blind
from experiments.ray_v96 import Abstract, SEEDS, ARMS, evaluate, CKPT


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    report = {}
    for arm in ARMS:
        report[arm] = {}
        for seed in SEEDS:
            net = Abstract(arm,seed).restore(seed)
            results = report[arm][seed] = {}
            for name,rows in blind():
                texts = [q for q,p in rows]
                ids = net.tok(texts,padding=True,return_tensors="pt").input_ids
                binding = net(ids,True)[2].ge(0)
                bound = (binding*torch.tensor([1,2,4,8])).sum(1).tolist()
                masks = [r["forced"] for r in net.predict(texts)]
                refs = [evaluate(p[:3]) for q,p in rows]
                truth = [evaluate(p) for q,p in rows]
                results[name] = dict(n=len(rows),bound=sum(a==b for a,b in zip(bound,refs)),
                    correct=sum(a==b for a,b in zip(masks,truth)),
                    opposite=sum(a==15-b for a,b in zip(masks,truth)),
                    binding_ok_decision_bad=sum(a==b and c!=d for a,b,c,d in zip(bound,refs,masks,truth)),
                    same_after_negation=sum(masks[i]==masks[i+2] for i in range(len(rows)) if i%4<2))
    (CKPT/"binding.json").write_text(json.dumps(report,indent=2)+"\n")
    for arm,results in report.items():
        print(arm,{k:sum(r[k] for s in results.values() for r in s.values()) for k in results[17]["devices"]})


if __name__=="__main__":
    main()
