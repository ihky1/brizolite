"""One text decision with a local Nova-17.1 adapter and no teacher dependencies."""
from experiments.ray17_predict import Path, json, tokenizer, encode, TYPES, letters, torch, features, verify, load_file, response
from experiments.ray_v171 import install, route

OUT = Path('checkpoints/ray-v17.1')


def restore(lm,weights):
    params = install(lm)
    if set(params)!=set(weights):
        raise ValueError('Adapter keys differ from final-block LoRA')
    with torch.no_grad():
        for key,p in params.items():
            if weights[key].shape!=p.shape:
                raise ValueError(key)
            p.copy_(weights[key])
    return lm.eval().requires_grad_(False)


def load(base,device='cpu',mode='adaptive'):
    from transformers import Qwen3_5ForConditionalGeneration
    if mode not in ('adaptive','once','twice'):
        raise ValueError(mode)
    path = Path(base)
    read = lambda k:json.loads((OUT/(k+'.json')).read_text())
    for name,digest in read('models')['base']['files'].items():
        verify(path/name,digest)
    name = 'adapter.safetensors'
    verify(OUT/name,read('checksums')[name])
    tok = tokenizer(path)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,
        dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float32,
        attn_implementation='sdpa').to(device).requires_grad_(False)
    restore(lm,load_file(str(OUT/name)))
    stats = read('training')
    gate = torch.tensor(stats['gate'],device=device)
    labels = letters(tok)

    @torch.no_grad()
    def predict(kind,state,question,options):
        typ = TYPES.index(kind)
        if kind=='noul':
            if len(options)!=2:
                raise ValueError('Expected Yes and No descriptions')
            options = ['Yes: '+options[0],'No: '+options[1]]
        else:
            options = [f'{j}: {s}' for j,s in enumerate(options)]
        def score(twice):
            ids = encode(tok,kind,state,question,options,twice)
            if len(ids)>lm.config.text_config.max_position_embeddings:
                raise ValueError('Prompt exceeds context')
            x = torch.tensor([ids],device=device)
            return features(lm,x,torch.ones_like(x),labels)[1][:,:len(options)]
        z = score(mode=='twice')
        if mode=='adaptive' and route(z,torch.tensor([typ],device=device),gate).item():
            z = score(True)
        return response(kind,(z[0]/stats['temps'][mode][typ]).softmax(0))
    return predict
