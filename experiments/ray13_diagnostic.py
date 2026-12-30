"""Post hoc sign intervention, explicitly unavailable at normal inference."""
import json
import numpy as np
import torch
from experiments.ray13_runtime import Nova
from experiments.ray13_eval import decode,ROOT,OUT,read


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    data = decode()
    groups = read(ROOT/'local.json')[:160]
    y = np.array([v[2] for v in groups],dtype=bool)
    # Separate has no bypass. Flipping the multiplier sign flips the answer.
    p = data['separate'][:640].reshape(-1,4)
    pol = data['separate_sign'][:640].reshape(-1,4)
    assert not (p==.5).any() and not (pol==.5).any()
    wrong = (pol>.5)!=np.array([False,False,True,True])
    corrected = ((p>.5)^wrong)==y
    out = dict(separate=dict(n=640,correct=int(corrected.sum()),exact=int(corrected.all(1).sum())))
    # For the hybrid, retain both raw branches and change only polarity.
    model = Nova()
    indices = [40*i+j for i in range(4) for j in range(0,40,4)]
    pairs = [p for i in indices for p in groups[i][1]]
    raw,sign = [],[]
    def capture(target):
        def hook(module,args,result):
            target.append(result.flatten().numpy())
        return hook
    model.reasoner.semantic.register_forward_hook(capture(raw))
    model.reasoner.polarity.register_forward_hook(capture(sign))
    logits = []
    def save(module,args,result):
        logits.append(result[0].numpy())
    model.reasoner.register_forward_hook(save)
    model.predict(pairs)
    z = np.concatenate(logits)
    m = -np.tanh(np.concatenate(sign)*.5)
    oracle = np.tile([1,1,-1,-1],len(indices))*np.abs(m)
    fixed = z+(oracle-m)*np.concatenate(raw)
    out['hybrid'] = dict(indices=indices,n=len(z),original=int(((z>0)==y[indices].flatten()).sum()),
                         corrected=int(((fixed>0)==y[indices].flatten()).sum()))
    print(out)
    (OUT/'diagnostic.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
