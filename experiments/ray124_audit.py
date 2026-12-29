"""CPU reconstruction of adaptive decisions and ordered action rollouts."""
import json
import torch
from torch import nn
from safetensors.torch import load_file
from experiments.ray124_data import BASE,OUT,trajectories,encode
from experiments.ray_v124 import Simulator,Adaptive,adapt,head,load_base,pool,rollout


class Nova:
    def __init__(self,base=BASE):
        self.tok,lm = load_base(base,'cpu')
        self.net = lm.model
        adapt(self.net)
        clf = head(self.net,'lora')
        state = load_file(OUT/'adaptive.safetensors')
        clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
        weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
        assert set(weights)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(weights,strict=False)
        sim = Simulator()
        sim.load_state_dict(load_file(OUT/'future.safetensors'))
        gate = nn.Sequential(nn.Linear(1024,64),nn.GELU(),nn.Linear(64,1))
        gate.load_state_dict(load_file(OUT/'gate.safetensors'))
        self.model = Adaptive(clf,sim,gate,'adaptive').eval()

    @torch.inference_mode()
    def predict(self,pairs,actions=None):
        """Return P(yes) on text, or after each supplied zero-based flag flip."""
        rows = encode(self.tok,pairs)
        outputs = []
        if actions is not None:
            actions = torch.as_tensor(actions,dtype=torch.long)
            if (actions.ndim!=2 or len(actions)!=len(rows) or not 1<=actions.size(1)<=5
                    or actions.min()<0 or actions.max()>3):
                raise ValueError('Expected one to five action slots from 0 to 3 per scene')
        for i in range(0,len(rows),8):
            batch = [torch.tensor(r) for r in rows[i:i+8]]
            ids = nn.utils.rnn.pad_sequence(batch,batch_first=True)
            pos = torch.tensor([len(r)-1 for r in batch])
            h = pool(self.net,ids,pos,'lora')
            if actions is None:
                z = self.model(h)
            else:
                z = self.model.clf(rollout(self.model.sim,h,actions[i:i+8])).squeeze(-1)
            outputs.append(z.sigmoid())
        return torch.cat(outputs)


def main():
    torch.set_num_threads(4)
    model = Nova()
    groups = list(trajectories(True))
    ids = list(range(0,128,8))
    scores = json.loads((OUT/'adaptive.json').read_text())
    text = model.predict([p for i in ids for p in groups[i][1]]).view(-1,5)
    future = model.predict([groups[i][0][0] for i in ids],[groups[i][2] for i in ids])
    audit = dict(indices=ids)
    for k,p,z in [('text',text,torch.tensor(scores['probe']).view(-1,11)[ids,6:]),
                  ('rollout',future,torch.tensor(scores['rollout']).view(-1,5)[ids])]:
        audit[k] = dict(n=p.numel(),same=int(((p>.5)==(z>0)).sum()))
    print(audit)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
