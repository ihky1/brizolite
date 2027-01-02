"""Neural line parser, object memory, explicit JEPA rollout and typed query readout."""
import numpy as np
from experiments.ray182_data import (OUT, PARENT, OPS, KINDS, SEEDS, json, Path, token_map, words, eligible, step)
from experiments.ray_v182 import torch, load_file, verify, load_encoder, Ground, encode
from experiments.prism07_model import Dynamics


def executor():
    path = OUT.parent/'prism-v0.11/jepa.safetensors'
    verify(path,json.loads((OUT/'data.json').read_text())['prism'])
    state = load_file(str(path))
    model = Dynamics('jepa',state['bank'])
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def header(text,scores):
    tokens = words(text)
    tags = scores[1][:len(tokens)].argmax(-1)
    names = [w for w,t in zip(tokens,tags) if t==1 and not w.isdecimal()]
    values = [int(w) for w,t in zip(tokens,tags) if t==2 and w.isdecimal()]
    if len(names)!=4 or len(set(names))!=4 or len(values)!=4 or max(values)>7:
        raise ValueError('Expected four distinct name and value pairs')
    return names,values


def parse_line(text,scores,names,query=False,*,constrained=False,options=()):
    tokens = words(text)
    intent,tags,roles = scores
    group = range(7,11) if query else range(1,7)
    mentions = [i for i,w in enumerate(tokens) if w in names]
    numbers = [int(w) for w,t in zip(tokens,tags.argmax(-1)) if t==2 and w.isdecimal()]
    if constrained:
        count = len(set(tokens[i] for i in mentions))
        if query:
            # Infer the result type only from the supplied option vocabulary.
            if options and all(o in names for o in options):
                group = [8] if count==0 else [9]
            elif options and all(o.isdecimal() for o in options):
                group = [7] if count<2 else [7,10]
            else:
                group = [i for i in group if i!=10 or count>=2]
        else:
            group = [idx for idx in group if (count>=2 or idx in (2,3))
                     and (idx>=4 or (len(numbers)==1 and (KINDS[idx],numbers[0]) in OPS))]
            if not group:
                raise ValueError('No valid operation')
    kind = KINDS[max(group,key=lambda i:intent[i])]
    if kind=='owner':
        if len(numbers)!=1:
            raise ValueError('Missing item ID')
        return kind,numbers[0],None
    if not mentions:
        raise ValueError('No matching object')
    a = max(mentions,key=lambda i:roles[0,i])
    src = names.index(tokens[a])
    dst = src
    if kind in ('move','swap','copy','gate','sum'):
        candidates = [i for i in mentions if tokens[i]!=tokens[a]]
        if not candidates:
            raise ValueError('Second participant missing')
        b = max(candidates,key=lambda i:roles[1,i])
        dst = names.index(tokens[b])
    if query:
        return kind,src,dst
    if kind in ('move','add','remove'):
        if len(numbers)!=1:
            raise ValueError('Ambiguous quantity')
        n = numbers[0]
    else:
        n = 1
    return OPS.index((kind,n)),src,dst


def parse(lines,scores,constrained=False):
    names,initial = header(lines[0],scores[0])
    acts = [parse_line(t,s,names,constrained=constrained) for t,s in zip(lines[1:-1],scores[1:-1],strict=True)]
    return dict(names=names,initial=initial,actions=acts)


def answer(memory,final,query,options):
    kind,a,b = query
    if kind=='lookup':
        value = final[a]
    elif kind=='sum':
        value = final[a]+final[b]
    else:
        item = a if kind=='owner' else memory['initial'][a]
        if final.count(item)!=1:
            raise ValueError('No unique owner')
        value = memory['names'][final.index(item)]
    if options.count(str(value))!=1:
        raise ValueError('No unique matching answer')
    return options.index(str(value))


@torch.inference_mode()
def execute(prism,memories):
    if not memories:
        return []
    initial = torch.tensor([m['initial'] for m in memories])
    actions = torch.tensor([m['actions'] for m in memories])
    return prism(initial,actions,hard=True)[1].argmax(-1).tolist()


def symbolic(memory):
    state = tuple(memory['initial'])
    states = []
    for act in memory['actions']:
        state = step(state,act)
        states.append(list(state))
    return states


def load(path,key='ettin',device='cpu',seed=17,fallback=None,constrained=False,retry_unhandled=False):
    """Supply a compatible 18.1 callable as fallback for requests outside the line contract."""
    from tokenizers import Tokenizer
    if key not in ('base','know','ettin') or seed not in SEEDS:
        raise ValueError('Unknown encoder or seed')
    path = Path(path)
    read = lambda k:json.loads((OUT/(k+'.json')).read_text())
    for name,digest in read('models')[key]['files'].items():
        verify(path/name,digest)
    adapter = OUT.parent/'ray-v18'/(key+'.safetensors')
    if key!='ettin':
        verify(adapter,read('data')['parent'][adapter.name])
    lm = load_encoder(key,path,device,adapter)
    tok = Tokenizer.from_file(str(path/'tokenizer.json'))
    file = f'{key}-{seed}.safetensors'
    verify(OUT/file,read('checksums')[file])
    net = Ground(256 if key=='ettin' else 2560)
    net.load_state_dict(load_file(str(OUT/file)))
    net.to(device).eval()
    prism = executor()

    @torch.inference_mode()
    def predict(kind,state,question,options):
        if not eligible((kind,state,question,options,None)):
            if fallback is not None:
                return fallback(kind,state,question,options)
            return dict(unhandled='Outside structured contract')
        lines = state.splitlines()+[question]
        try:
            feat,mask = encode(lm,[token_map(tok,t) for t in lines],key)
            outputs = net(feat.bfloat16(),mask)
            scores = list(zip(*(x.cpu().numpy() for x in outputs)))
            memory = parse(lines,scores,constrained)
            states = execute(prism,[memory])[0]
            query = parse_line(question,scores[-1],memory['names'],True,constrained=constrained,options=options)
            index = answer(memory,states[-1],query,list(options))
            return dict(index=index,states=states,query=query,**memory)
        except ValueError as exc:
            if retry_unhandled and fallback is not None:
                return fallback(kind,state,question,options)
            return dict(unhandled=str(exc))
    return predict
