"""One universal CPU adapter with an optional unknown-task score."""
import json
from safetensors.torch import load_file
import torch
from torch import nn
from experiments.ray127_data import OUT,BASE,encode,LIMIT,prompts
from experiments.ray_v127 import Router,load_base,adapt,head,pool


class Nova:
    def __init__(self,mode='invariant',base=BASE):
        if mode not in ('invariant','bce','with_prism','without_prism'):
            raise ValueError(mode)
        self.tok,lm = load_base(base,'cpu')
        self.net = lm.model
        adapt(self.net)
        self.clf = head(self.net,'lora').eval()
        state = load_file(OUT/f'{mode}.safetensors')
        self.clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
        weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
        assert set(weights)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(weights,strict=False)
        self.detector = Router()
        self.detector.head[-1] = nn.Linear(64,2)
        self.detector.load_state_dict(load_file(OUT/'detector.safetensors'))
        self.detector.eval()

    @torch.inference_mode()
    def predict(self,pairs):
        rows = encode(self.tok,pairs)
        outputs = []
        for i in range(0,len(rows),8):
            batch = rows[i:i+8]
            x = torch.full((len(batch),LIMIT),-1,dtype=torch.long)
            for j,t in enumerate(batch):
                x[j,:len(t)] = torch.tensor(t)
            pos = torch.tensor([len(t)-1 for t in batch])
            novelty = self.detector(x).softmax(1)[:,1]
            features = pool(self.net,x[:,:int(pos.max())+1].clamp_min(0),pos,'lora')
            pred = self.clf(features).flatten().sigmoid()
            outputs.extend(dict(yes=p,unknown=s) for p,s in zip(pred.tolist(),novelty.tolist()))
        return outputs


def audit():
    from experiments.ray127_eval import decode
    torch.set_num_threads(4)
    indices = [i*160+j for i in range(4) for j in range(8)]
    pairs = prompts()
    results = Nova().predict([pairs[i] for i in indices])
    scores = decode()
    checks = {k:sum((scores[k][i]>.5)==bool(r[field]>.5) for i,r in zip(indices,results))
              for k,field in [('invariant','yes'),('unknown','unknown')]}
    (OUT/'audit.json').write_text(json.dumps(dict(indices=indices,**{k:int(v) for k,v in checks.items()})))
    print(checks)


if __name__=='__main__':
    audit()
