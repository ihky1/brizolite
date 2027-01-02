"""Research inference. No simulator, teacher weights or gold actions."""
from experiments.ray18_predict import (OUT as PRIOR, Path, json, tokenizer, encode, TYPES,
    letters, torch, verify, load_file, response, restore, hidden, decide)
from experiments.ray_v181 import Tracker, events, gather, SEEDS

OUT = Path('checkpoints/ray-v18.1')


def tracker(arm,mode,seed,device='cpu'):
    if arm not in ('base','know') or mode not in ('plain','prism') or seed not in SEEDS:
        raise ValueError('Specify base or know, plain or prism and a trained seed')
    filename = f'{arm}-{mode}-{seed}.safetensors'
    verify(OUT/filename,json.loads((OUT/'checksums.json').read_text())[filename])
    net = Tracker()
    del net.predict
    net.load_state_dict(load_file(str(OUT/filename)))
    return net.to(device).eval().requires_grad_(False)


def load(base,arm,mode,device='cpu',seed=17):
    from transformers import Qwen3_5ForConditionalGeneration
    net = tracker(arm,mode,seed,device)
    path = Path(base)
    read = lambda k:json.loads((OUT/(k+'.json')).read_text())
    for name,digest in read('models')[arm]['files'].items():
        verify(path/name,digest)
    name = arm+'.safetensors'
    verify(PRIOR/name,read('data')['parent'][name])
    tok = tokenizer(path)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(str(path),local_files_only=True,
        dtype=torch.bfloat16 if str(device).startswith('cuda') else torch.float32,
        attn_implementation='sdpa').to(device)
    head = restore(lm,load_file(str(PRIOR/name)))
    weight = lm.lm_head.weight[letters(tok)]
    temps = read(arm+'-training')['temps'][f'{mode}-{seed}']

    @torch.no_grad()
    def predict(kind,state,question,options):
        typ = TYPES.index(kind)
        if kind=='noul':
            if len(options)!=2:
                raise ValueError('Expected Yes and No descriptions')
            options = ['Yes: '+options[0],'No: '+options[1]]
        else:
            options = [f'{j}: {s}' for j,s in enumerate(options)]
        ids = encode(tok,kind,state,question,options,True)
        if len(ids)>lm.config.text_config.max_position_embeddings:
            raise ValueError('Prompt exceeds context')
        x = torch.tensor([ids],device=device)
        m = torch.ones_like(x)
        h = hidden(lm,x,m,False)
        z = decide(h[:,-1],weight,head,torch.tensor([typ],device=device))
        z,_,_,_ = net(*gather(h,m,[events(ids)]),h[:,-1],z)
        return response(kind,(z[0,:len(options)]/temps[typ]).softmax(0))
    return predict
