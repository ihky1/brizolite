"""Research inference from a local Qwen3 checkpoint and a Nova-16 adapter."""
import json
from pathlib import Path
from experiments.ray_v16 import torch,load_base,last,restore,verify
from experiments.ray15_format import direct

OUT = Path('checkpoints/ray-v16')


def load(size,base,device='cpu'):
    base = Path(base)
    key = 'ray'+size
    spec = json.loads((OUT/'models.json').read_text())[size]
    for name,digest in spec['files'].items():
        verify(base/name,digest)
    adapter = OUT/(key+'.safetensors')
    verify(adapter,json.loads((OUT/'checksums.json').read_text())[adapter.name])
    temperature = json.loads((OUT/'training.json').read_text())['arms'][key]['temperature']
    tok,lm = load_base(str(base),device)
    restore(lm.model,adapter)
    letters = [tok.encode(c,add_special_tokens=False)[0] for c in 'ABCDEF']
    proj = lm.lm_head.weight[letters].float()

    @torch.no_grad()
    def predict(context,question,options):
        if not 2<=len(options)<=6:
            raise ValueError('Expected two to six choices')
        content = direct(context,question,options)
        x = tok.apply_chat_template([dict(role='user',content=content)],enable_thinking=False,
                                    add_generation_prompt=True,return_tensors='pt').to(device)
        if x.size(1)>lm.config.max_position_embeddings:
            raise ValueError('Prompt is too long')
        z = last(lm.model,x,torch.tensor([x.size(1)-1],device=device))@proj[:len(options)].T
        p = (z[0]/temperature).softmax(0)
        return options[int(p.argmax())],p.tolist()
    return predict
