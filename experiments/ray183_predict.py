"""Line cascade. Large encoder receives only the rows rejected by Ettin."""
import numpy as np
from experiments.ray183_data import OUT, SEEDS, json, Path, token_map
from experiments.ray182_predict import (verify, encode, load_encoder, load_file, Ground, torch,
    executor, eligible, parse, execute, parse_line, answer)


def confidence(scores):
    def peak(x):
        return 1/np.exp(x-x.max(-1,keepdims=True)).sum(-1)
    intent,_,roles = scores
    op = intent.argmax(-1)
    src,dst = peak(roles).T
    return np.minimum.reduce([peak(intent),np.where(np.isin(op,[0,8]),1.,src),
                              np.where(np.isin(op,[1,4,5,6,10]),dst,1.)])


def cascade(small,large,lines):
    scores = small(lines)
    route = confidence(scores)<.90
    if large is not None and route.any():
        replacement = large([line for line,flag in zip(lines,route) if flag])
        for a,b in zip(scores,replacement,strict=True):
            a[route] = b
    return scores,route


def scorer(path,key,seed,device,root=OUT):
    from tokenizers import Tokenizer
    if key not in ('base','know','ettin') or seed not in SEEDS:
        raise ValueError('Unknown encoder or seed')
    path = Path(path)
    read = lambda k:json.loads((root/(k+'.json')).read_text())
    for name,digest in read('models')[key]['files'].items():
        verify(path/name,digest)
    adapter = root.parent/'ray-v18'/(key+'.safetensors')
    if key!='ettin':
        verify(adapter,read('data')['parent'][adapter.name])
    lm = load_encoder(key,path,device,adapter)
    tok = Tokenizer.from_file(str(path/'tokenizer.json'))
    file = f'{key}-{seed}.safetensors'
    verify(root/file,read('checksums')[file])
    net = Ground(256 if key=='ettin' else 2560)
    net.load_state_dict(load_file(str(root/file)))
    net.to(device).eval()

    @torch.inference_mode()
    def infer(lines):
        feat,mask = encode(lm,[token_map(tok,t) for t in lines],key)
        return [v.cpu().numpy() for v in net(feat.bfloat16(),mask)]
    return infer


def load(path='.ettin',key='ettin',seed=17,device='cpu',expert=None,constrained=False):
    small = scorer(path,key,seed,device)
    if expert and (key!='ettin' or expert[0] not in ('base','know')):
        raise ValueError('Pass an Ettin path and expert=(key, path)')
    large = scorer(expert[1],expert[0],seed,device) if expert else None
    prism = executor()

    def predict(kind,state,question,options):
        if not eligible((kind,state,question,options,None)):
            return dict(unhandled='Outside structured contract')
        lines = state.splitlines()+[question]
        raw,route = cascade(small,large,lines)
        scores = list(zip(*raw))
        escalated = np.flatnonzero(route).tolist() if large else []
        try:
            memory = parse(lines,scores,constrained)
            states = execute(prism,[memory])[0]
            query = parse_line(question,scores[-1],memory['names'],True,constrained=constrained,options=options)
            return dict(index=answer(memory,states[-1],query,list(options)),states=states,
                        query=query,escalated=escalated,**memory)
        except ValueError as exc:
            return dict(unhandled=str(exc),escalated=escalated)
    return predict
