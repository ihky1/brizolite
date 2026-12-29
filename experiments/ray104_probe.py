"""Exploratory reversal probe, independent of checkpoint selection."""
import json
import numpy as np
import torch
from experiments.ray_v104 import ROOT, Unified, model

QUESTIONS = [
    ('Score: {}. Minimum: {}.', 'Does the player qualify?', 'Is the score below the minimum?'),
    ('Результат: {}. Мінімум: {}.', 'Гравець проходить?', 'Результат нижчий за мінімум?'),
    ('Puntos: {}. Mínimo: {}.', '¿Se clasifica?', '¿Está por debajo del mínimo?'),
    ('Score : {}. Minimum : {}.', 'Le joueur est-il qualifié ?', 'Le score est-il inférieur au minimum ?')]


def probe(net):
    pairs = [(doc.format(v,limit),q) for doc,a,b in QUESTIONS
             for limit in range(110,210,5) for v in (limit+3,limit-3) for q in (a,b)]
    z = np.array(net.score(pairs)).reshape(-1,2,2)
    ok = (z>0)==np.eye(2,dtype=bool)
    return dict(contexts=len(pairs)//2,accuracy=float(ok.mean()),opposites=float(ok.all(2).mean()),
                changed_question=float(((z[:,:,0]>0)!=(z[:,:,1]>0)).mean()),
                original_pair=float(ok[:,:,0].all(1).mean()),all_four=float(ok.all((1,2)).mean()))


def fit_check():
    from experiments.ray_v104 import groups,load_file,PRISM
    from hashlib import sha256
    w = load_file(PRISM/'jepa.safetensors')
    old = load_file('checkpoints/prism-v0.7/jepa.safetensors')
    assert torch.equal(w['bank'],old['bank'])
    delta = sum(float((v-old[k]).square().sum()) for k,v in w.items())**.5
    assert delta>0
    (PRISM/'training.json').write_text(json.dumps(dict(parent='prism-v0.7/jepa.safetensors',
        device='H100',steps=128,rows=32768,seconds=None,seed=17,delta_l2=delta,
        total=sum(v.numel() for k,v in w.items() if k!='bank'),
        trainable=sum(v.numel() for k,v in w.items() if k!='bank'),
        sha256=sha256((PRISM/'jepa.safetensors').read_bytes()).hexdigest()),indent=2))
    pool = list(groups(4608))
    train = {tuple(g) for g in pool[:4096]}
    fresh = [g for g in pool[4096:] if tuple(g) not in train]
    result = {}
    for arm in ('parent','control','prism'):
        net = Unified().load() if arm=='parent' else model(arm)
        result[arm] = {}
        for label,subset in [('pool',pool[:256]),('fresh',fresh)]:
            z = np.array(net.score([p for g in subset for p in g])).reshape(-1,4,2)
            ok = (z>0)==np.array([True,False])
            result[arm][label] = dict(n=len(subset),accuracy=float(ok.mean()),paired=float(ok.all(2).mean()))
    (ROOT/'fit.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    torch.set_num_threads(3)
    out = {'parent':probe(Unified().load())}
    for arm in ('control','prism'):
        out[arm] = probe(model(arm))
    (ROOT/'probe.json').write_text(json.dumps(out,indent=2))
    fit_check()
