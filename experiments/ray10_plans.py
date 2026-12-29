"""Diagnostic crossover between the original Prism and Ray's latent prediction."""
import json
import numpy as np
import torch
from safetensors.torch import load_file
from experiments.ray97_prism import scenes,worlds,rank_bits,planning,score,new_rules,evaluate
from experiments.ray_v10 import CKPT,Universal,restore,encode


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    report,outputs = worlds()
    rows = list(scenes())
    starts = np.array([s for _,s,*_ in rows])
    truth = np.array([r[-1] for r in rows])
    core = Universal().load()
    bank = load_file('checkpoints/prism-v0.7/jepa.safetensors')['bank']
    states = []
    current = starts
    for i in range(2):
        docs = [' '.join(f'{name}={v}' for name,v in zip(row[0],s)) for row,s in zip(rows,current)]
        x = torch.from_numpy(encode(core.tok,docs,[r[3][i] for r in rows])).long()
        z = torch.cat([core.state(core.embed(b)).view(-1,4,256) for b in x.split(64)])
        current = (z@bank.T).argmax(-1).numpy()
        states.append(current)
    report['aligned'] = score(np.stack(states,1),truth,starts,np.ones((len(rows),2),bool))
    outputs['aligned'] = rank_bits(current).reshape(-1,3,4)
    gold = [evaluate(p) for q,p in new_rules()]
    correct = (outputs['oracle'][:,None,:,:]&np.array(gold)[None,:,None,None])!=0
    valid = correct.sum(2)==1
    target = correct.argmax(2)
    report['decisions'] = int(valid.sum())
    report['selection'] = {}
    for key,net in [('core98',restore(17)),('core10',core)]:
        rules = [m for m,_ in net.infer([q for q,p in new_rules()])]
        report['selection'][key] = {k:float(planning(v,rules,valid,target).sum()/valid.sum()) for k,v in outputs.items()}
    (CKPT/'plans.json').write_text(json.dumps(report,indent=2))
    print(report['selection'])


if __name__=='__main__':
    main()
