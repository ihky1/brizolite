"""Experimental single-request text inference with pinned transformers 5.17."""
from pathlib import Path
import json
from experiments.ray17_format import tokenizer,encode,TYPES,letters
from experiments.ray_v17 import torch,Decision,features,verify
from safetensors.torch import load_file

OUT = Path('checkpoints/ray-v17')


def response(kind,p):
    if kind=='choice':
        return dict(index=int(p.argmax()),probabilities=p.tolist())
    if kind=='noul':
        return dict(yes=float(p[0]),no=float(p[1]))
    if kind=='score':
        return dict(score=float(p@torch.linspace(0,1,len(p),device=p.device)),probabilities=p.tolist())
    raise ValueError(kind)


def load(base,device='cpu',mode='distilled',twice=True):
    from transformers import Qwen3_5ForConditionalGeneration
    if mode not in ('base','gold','distilled'):
        raise ValueError(mode)
    base = Path(base)
    read = lambda k:json.loads((OUT/(k+'.json')).read_text())
    for name,digest in read('models')['base']['files'].items():
        verify(base/name,digest)
    tok = tokenizer(base)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(str(base),local_files_only=True,
            dtype=torch.bfloat16 if device=='cuda' else torch.float32,
            attn_implementation='sdpa').to(device).eval().requires_grad_(False)
    head = None
    if mode!='base':
        name = mode+'.safetensors'
        verify(OUT/name,read('checksums')[name])
        head = Decision(lm.config.text_config.hidden_size)
        head.load_state_dict(load_file(str(OUT/name)))
        head.to(device).eval()
    temps = read('training')['temps'][mode+('_twice' if twice else '_once')]

    @torch.no_grad()
    def predict(kind,state,question,options):
        if kind=='noul':
            if len(options)!=2:
                raise ValueError('Provide descriptions in yes/no order')
            options = ['Yes: '+options[0],'No: '+options[1]]
        else:
            options = [f'{j}: {s}' for j,s in enumerate(options)]
        ids = encode(tok,kind,state,question,options,twice)
        if len(ids)>lm.config.text_config.max_position_embeddings:
            raise ValueError('Prompt exceeds context')
        x = torch.tensor([ids],device=device)
        h,z = features(lm,x,torch.ones_like(x),letters(tok))
        t = TYPES.index(kind)
        if head is not None:
            z = head(h.float(),z,torch.tensor([t],device=device))
        return response(kind,(z[0,:len(options)]/temps[t]).softmax(0))
    return predict
