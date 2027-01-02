"""Typed line decoding, object memory and learned expert selection."""
from experiments.ray183_predict import (scorer, verify, np, torch, executor, eligible, parse, execute,
    parse_line, answer)
from experiments.ray184_data import OUT, json
from experiments.ray_v184 import features


def gate(key,seed):
    name = f'route-{key}-{seed}.json'
    verify(OUT/name,json.loads((OUT/'checksums.json').read_text())[name])
    weights = np.array(json.loads((OUT/name).read_text()))
    return lambda scores: features(scores)@weights>.05


def load(path='.ettin',key='ettin',seed=17,device='cpu',expert=None,constrained=True):
    if expert and (key!='ettin' or expert[0] not in ('base','know')):
        raise ValueError('Pass an Ettin path and expert=(key, path)')
    small = scorer(path,key,seed,device,OUT)
    if expert:
        route = gate(expert[0],seed)
        large = scorer(expert[1],expert[0],seed,device,OUT)
    prism = executor()

    def predict(kind,state,question,options):
        if not eligible((kind,state,question,options,None)):
            return dict(unhandled='Outside structured contract')
        lines = state.splitlines()+[question]
        raw = small(lines)
        selected = np.flatnonzero(route(raw)).tolist() if expert else []
        if selected:
            replacements = large([lines[i] for i in selected])
            for a,b in zip(raw,replacements,strict=True):
                a[selected] = b
        scores = list(zip(*raw))
        try:
            memory = parse(lines,scores,constrained)
            states = execute(prism,[memory])[0]
            query = parse_line(question,scores[-1],memory['names'],True,constrained=constrained,options=options)
            return dict(index=answer(memory,states[-1],query,list(options)),states=states,
                        query=query,escalated=selected,**memory)
        except ValueError as exc:
            return dict(unhandled=str(exc),escalated=selected)
    return predict
