"""Research inference with one matching parent and one trained Pulsar-18 adapter."""
from experiments.ray17_predict import Path, json, tokenizer, encode, TYPES, letters, torch, verify, load_file, response
from experiments.ray_v18 import install, hidden, decide, Decision

OUT = Path('checkpoints/ray-v18')


def restore(lm,state):
    params = install(lm)
    head = Decision(lm.lm_head.weight.size(1)).to(lm.lm_head.weight.device)
    expected = set(params)|{'head.'+k for k in head.state_dict()}
    if expected!=set(state):
        raise ValueError('Adapter keys do not match Pulsar-18')
    head.load_state_dict({k:state['head.'+k] for k in head.state_dict()})
    with torch.no_grad():
        for key,p in params.items():
            if state[key].shape!=p.shape:
                raise ValueError(key)
            p.copy_(state[key])
    lm.eval().requires_grad_(False)
    return head.eval().requires_grad_(False)


def load(base,arm,device='cpu',mode='noncausal'):
    from transformers import Qwen3_5ForConditionalGeneration
    if mode not in ('noncausal','causal','twice') or arm not in ('base','know'):
        raise ValueError('Expected base or know and a measured inference mode')
    path = Path(base)
    read = lambda k:json.loads((OUT/(k+'.json')).read_text())
    for name,digest in read('models')[arm]['files'].items():
        verify(path/name,digest)
    name = arm+'.safetensors'
    verify(OUT/name,read('checksums')[name])
    tok = tokenizer(path)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,
        dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float32,
        attn_implementation='sdpa').to(device)
    head = restore(lm,load_file(str(OUT/name)))
    weight = lm.lm_head.weight[letters(tok)]
    temps = read(arm+'-training')['temps'][mode]

    @torch.no_grad()
    def predict(kind,state,question,options):
        typ = TYPES.index(kind)
        if kind=='noul':
            if len(options)!=2:
                raise ValueError('Expected Yes and No descriptions')
            options = ['Yes: '+options[0],'No: '+options[1]]
        else:
            options = [f'{j}: {s}' for j,s in enumerate(options)]
        ids = encode(tok,kind,state,question,options,mode=='twice')
        if len(ids)>lm.config.text_config.max_position_embeddings:
            raise ValueError('Prompt exceeds context')
        x = torch.tensor([ids],device=device)
        h = hidden(lm,x,torch.ones_like(x),mode=='noncausal')[:,-1]
        z = decide(h,weight,head,torch.tensor([typ],device=device))
        return response(kind,(z[0,:len(options)]/temps[typ]).softmax(0))
    return predict
