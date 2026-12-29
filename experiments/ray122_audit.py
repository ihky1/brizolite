"""Reconstruct local checkpoints and test latent edits on fresh in-domain scenes."""
import json
import torch
from safetensors.torch import load_file
from experiments.ray122_data import BASE, OUT, encode, fresh, scenes
from experiments.ray_v122 import Prism, adapt, head, load_base, pool


class Decision:
    def __init__(self,mode,base=BASE):
        if mode not in ('ray','prism'):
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
        self.temperature = 1.0  # Synthetic calibration failed transfer.

    @torch.inference_mode()
    def features(self,pairs):
        rows = encode(self.tok,pairs)
        feats = []
        for i in range(0,len(rows),8):
            batch = [torch.tensor(r) for r in rows[i:i+8]]
            ids = torch.nn.utils.rnn.pad_sequence(batch,batch_first=True)
            pos = torch.tensor([len(r)-1 for r in batch])
            feats.append(pool(self.net,ids,pos,'lora'))
        return torch.cat(feats)

    @torch.inference_mode()
    def predict(self,pairs):
        return (self.clf(self.features(pairs)).flatten()/self.temperature).sigmoid().tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    indices = [80*i+j for i in range(8) for j in range(4)]
    pairs = [p for _,group in fresh() for p in group]
    audit = dict(indices=indices)
    for mode in ('ray','prism'):
        model = Decision(mode)
        z = model.clf(model.features([pairs[i] for i in indices])).flatten()
        gpu = torch.tensor(json.loads((OUT/f'{mode}.json').read_text())['fresh'])[indices]
        audit[mode] = dict(n=len(z),same=int(((z>0)==(gpu>0)).sum()),mae=float((z-gpu).abs().mean()))
        if mode=='prism':
            aux = Prism().eval()
            aux.load_state_dict(load_file(OUT/'predictor.safetensors'))
            groups,changes = zip(*scenes(32,12191))
            h = model.features([('New inventory. '+d,q) for g in groups for d,q in g])
            delta = torch.tensor(changes)
            error,copy = aux(h,delta)
            reverse,_ = aux(h,-delta)
            audit['latent'] = dict(n=len(h),pred=error.item(),copy=copy.item(),reversed=reverse.item())
        del model
    print(audit)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
