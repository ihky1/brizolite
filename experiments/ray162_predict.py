"""Research inference from a local Qwen3 checkpoint and a Nova-16 adapter and Gold head plus upper-block LoRA."""
import json
from pathlib import Path
from experiments.ray_v16 import torch,load_base,last,restore,verify
from experiments.ray15_format import direct

from experiments.ray_v161 import correction,load_file
from experiments.ray_v162 import MODES,adapt,merge
from types import SimpleNamespace

OUT = Path('checkpoints/ray-v16')
NEW = Path('checkpoints/ray-v16.1')


LATEST = Path('checkpoints/ray-v16.2')


def attach(net,path):
    view = SimpleNamespace(layers=net.layers[-8:])
    adapt(view)
    state = load_file(str(path))
    assert set(state)=={k for k,p in net.named_parameters() if p.requires_grad}
    net.load_state_dict(state,strict=False)
    merge(view)


def load(base,device='cpu',mode='nimble'):
    if mode not in MODES:
        raise ValueError(mode)
    size = '4B'
    base = Path(base)
    key = 'ray'+size
    spec = json.loads((OUT/'models.json').read_text())[size]
    for name,digest in spec['files'].items():
        verify(base/name,digest)
    adapter = OUT/(key+'.safetensors')
    verify(adapter,json.loads((OUT/'checksums.json').read_text())[adapter.name])
    weights = NEW/'gold.safetensors'
    verify(weights,json.loads((NEW/'checksums.json').read_text())[weights.name])
    temperature = json.loads((LATEST/'training.json').read_text())['arms'][mode]['temperature']
    tok,lm = load_base(str(base),device)
    restore(lm.model,adapter)
    update = LATEST/(mode+'.safetensors')
    verify(update,json.loads((LATEST/'checksums.json').read_text())[update.name])
    attach(lm.model,update)
    head = correction(lm.config.hidden_size)
    head.load_state_dict(load_file(str(weights)))
    head.to(device).eval()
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
        h = last(lm.model,x,torch.tensor([x.size(1)-1],device=device))
        z = (h@proj.T+head(h))[:,:len(options)]
        p = (z[0]/temperature).softmax(0)
        return options[int(p.argmax())],p.tolist()
    return predict
