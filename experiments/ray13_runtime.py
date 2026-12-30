"""One shared CPU Qwen backbone. Separate mode never encodes a joint prompt."""
import json
import torch
from torch import nn
from safetensors.torch import load_file
from experiments.ray13_data import BASE,LIMIT,OUT,encode,prompts
from experiments.ray_v13 import MODES,Reasoner,adapt,head,load_base,pool,segments


class Nova:
    def __init__(self,mode='hybrid',base=BASE):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.tok,lm = load_base(base,'cpu')
        self.net = lm.model
        adapt(self.net)
        self.clf = head(self.net,'lora').eval()
        state = load_file(OUT.parent/'ray-v12.7/invariant.safetensors')
        self.clf.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
        weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
        assert set(weights)=={k for k,p in self.net.named_parameters() if p.requires_grad}
        self.net.load_state_dict(weights,strict=False)
        self.reasoner = Reasoner(mode).eval()
        self.reasoner.load_state_dict(load_file(OUT/f'{mode}.safetensors'))

    @torch.inference_mode()
    def predict(self,pairs):
        def batch(rows):
            return nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],batch_first=True),torch.tensor([len(r)-1 for r in rows])
        def represent(texts,n):
            ids = self.tok(texts,add_special_tokens=False,return_attention_mask=False).input_ids
            return segments(self.net,*batch([t[:LIMIT-1]+[self.tok.eos_token_id] for t in ids]),n)
        result = []
        for i in range(0,len(pairs),8):
            part = pairs[i:i+8]
            s=q=j=None
            prior = torch.zeros(len(part))
            if self.mode!='separate':
                j = pool(self.net,*batch(encode(self.tok,part)),'lora')
                prior = self.clf(j).flatten()
            if self.mode!='joint':
                s = represent([d for d,_ in part],9)
                q = represent([v for _,v in part],5)
            z,sign = self.reasoner(s,q,j,prior)
            result.extend(z.sigmoid().tolist())
        return result


def audit():
    from experiments.ray13_eval import decode
    torch.set_num_threads(4)
    indices = [i*160+j for i in range(5) for j in range(4)]
    pairs = prompts()
    model = Nova()
    p = model.predict([pairs[i] for i in indices])
    gpu = decode()['hybrid'][indices]
    info = dict(indices=indices,same=int(((torch.tensor(p)>.5)==torch.tensor(gpu>.5)).sum()))
    print(info)
    (OUT/'audit.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    audit()
