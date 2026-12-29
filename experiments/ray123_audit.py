"""One-pass CPU inference and matched hardware spot checks."""
import json
import torch
from safetensors.torch import load_file
from experiments.ray123_data import BASE,OUT,worlds,encode
from experiments.ray_v123 import Simulator,adapt,head,load_base,pool


class Nova:
    def __init__(self,mode='joint',base=BASE):
        if mode not in ('control','joint'):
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
        self.sim = None
        if mode=='joint':
            self.sim = Simulator().eval()
            self.sim.load_state_dict(load_file(OUT/'simulator.safetensors'))

    @torch.inference_mode()
    def predict(self,pairs):
        """Return P(yes) and optional four state forecasts in canonical slot order."""
        rows = encode(self.tok,pairs)
        outputs = []
        for i in range(0,len(rows),8):
            batch = [torch.tensor(r) for r in rows[i:i+8]]
            ids = torch.nn.utils.rnn.pad_sequence(batch,batch_first=True)
            pos = torch.tensor([len(r)-1 for r in batch])
            h = pool(self.net,ids,pos,'lora')
            z = self.clf(h)
            if self.sim is not None:
                futures,edit = self.sim(h)
                z = torch.cat([z+edit,self.clf(futures).squeeze(-1)],1)
            outputs.append(z.sigmoid())
        return torch.cat(outputs)


def main():
    torch.set_num_threads(4)
    groups = list(worlds(56,68,4,91))
    idx = list(range(0,len(groups),16))
    audit = {'indices':idx}
    for mode in ('control','joint'):
        model = Nova(mode)
        p = model.predict([groups[i][0][0] for i in idx])
        gpu = torch.tensor(json.loads((OUT/f'{mode}.json').read_text())['causal'])[::5][idx]
        audit[mode] = dict(n=len(idx),same=int(((p[:,0]>.5)==(gpu>0)).sum()))
        if mode=='joint':
            gpu = torch.tensor(json.loads((OUT/'forecast.json').read_text())['forecast'])[idx]
            audit['forecast'] = dict(n=gpu.numel(),same=int(((p[:,1:]>.5)==(gpu>0)).sum()))
        del model
    print(audit)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
