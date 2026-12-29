"""Sensitivity of the existing 10.1 head to loss of one representation.
Zeroing features changes the input distribution. No retraining here.
"""
import json
from pathlib import Path
import numpy as np
import torch
from experiments.ray_v101 import Judgment,JUDGE
from experiments.ray101_eval import PRIVATE,band


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    rows = json.loads((PRIVATE/'core101.json').read_text())
    model = Judgment().load()
    modes = dict(original=[],without_core=[],without_e5=[])
    for i in range(0,len(rows),24):
        ids,x = model.inputs([(JUDGE,r['q'],r['d']) for r in rows[i:i+24]])
        core = model.core.embed(x)
        mask = ids.ne(model.tok.pad_token_id)
        h = model.multi(input_ids=ids,attention_mask=mask).last_hidden_state
        pooled = (h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
        for k,v in modes.items():
            f = torch.cat([h[:,0],pooled,core],1)
            if k=='without_core':
                f[:,768:] = 0
            elif k=='without_e5':
                f[:,:768] = 0
            v.extend((model.head(f).flatten()/model.temp).sigmoid().tolist())
    assert np.allclose(modes['original'],[r['core101'] for r in rows],atol=1e-5)
    results = {}
    for k,v in modes.items():
        results[k] = dict(matches=sum(band(p)==band(r['jev']) for p,r in zip(v,rows)),
                         mae=float(np.abs(np.array(v)-[r['jev'] for r in rows]).mean()),
                         changed=sum(band(p)!=band(q) for p,q in zip(v,modes['original'])),
                         shift=float(np.abs(np.array(v)-modes['original']).mean()))
    print(results)
    Path('runs/ray102/masking.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    run()
