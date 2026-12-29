"""Fresh CPU reconstruction, first square per template, no extra training."""
import json
from time import perf_counter
import torch
from safetensors.torch import load_file
from experiments.ray11_holdout import held
from experiments.ray12_data import BASE,encode
from experiments.ray_v121 import CKPT,ARMS,head,adapt,load_base,pool


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    start = perf_counter()
    tok,lm = load_base(BASE,'cpu')
    net = lm.model
    out = {'load_s':perf_counter()-start,'arms':{}}
    indices = [80*i+j for i in range(8) for j in range(4)]
    pairs = [p for _,group in held() for p in group]
    rows = encode(tok,[pairs[i] for i in indices])
    out['indices'] = indices
    for mode in ARMS:
        if mode=='lora':
            adapt(net)
        m = head(net,mode).eval()
        state = load_file(CKPT/f'{mode}.safetensors')
        m.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
        weights = {k[4:]:v for k,v in state.items() if k.startswith('net.')}
        assert set(weights)=={k for k,p in net.named_parameters() if p.requires_grad}
        net.load_state_dict(weights,strict=False)
        if mode in ('last','bidir','lora'):
            features = []
            for i in range(0,len(rows),8):
                ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows[i:i+8]],batch_first=True)
                pos = torch.tensor([len(r)-1 for r in rows[i:i+8]])
                features.append(pool(net,ids,pos,'multi' if mode=='last' else mode))
            x = torch.cat(features)
        z = m(x[:,:m[0].in_features]).flatten()
        gpu = torch.tensor(json.loads((CKPT/f'{mode}.json').read_text())['transfer'])[indices]
        out['arms'][mode] = dict(n=len(z),same=int(((z>0)==(gpu>0)).sum()),
                                 mae=float((z-gpu).abs().mean()))
        print(mode,out['arms'][mode],flush=True)
    (CKPT/'audit.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
