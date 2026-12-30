"""Semantic review of the frozen Qwen outputs, only for this two-person simulator."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from experiments.ray151_format import hypothesis

# + preserves the predicate, - reverses the two roles, ? is excluded.
SIGN = {
    'accepted the offer':'--', 'arrived first':'+?', 'arrived last':'?+',
    'attended the concert':'--', 'borrowed the pen':'-', 'caused the delay':'--',
    'caused the laughter':'--', 'did not accept the offer':'++',
    'did not attend the concert':'++', 'did not go out':'+', 'did not sign the form':'+',
    'gave away the ticket':'?-?', 'got the money':'--+', 'inspired the other person':'--',
    'joined first':'--', 'joined last':'--', 'laughed':'?', 'left first':'?--+',
    'left last':'?+?', 'lent the book':'-', 'owned the pen':'-', 'paid the money':'--',
    'provided help':'---', 'received help':'---', 'received the book':'--',
    'received the ticket':'--', 'signed the form':'--', 'was behind':'+',
    'was delayed':'?', 'was in front':'-', 'was inspired':'--', 'went out':''}


def audit(seed,raw):
    if sha256(raw).hexdigest()!='920693e91962ea09a8cc8a6bf2bfeaaacc0de135656ea881a2b2a6bf34806ef7':
        raise ValueError('Unreviewed teacher file')
    variants = json.loads(raw)['variants']
    rng = np.random.default_rng(17)
    counts = dict.fromkeys('+-?',0)
    pairs = []
    for d,q,a,b in seed:
        p = hypothesis('',q,'PERSON').split('Statement: ')[1].split('\n')[0]
        if not variants[p]:
            continue
        choices = variants[p]
        signs = SIGN[p[7:-1]]
        assert len(signs)==len(choices)
        s = str(rng.choice(choices))
        sign = signs[choices.index(s)]
        counts[sign]+=1
        if sign=='?':
            continue
        order = (a,b) if sign=='+' else (b,a)
        pairs.append([hypothesis(d,s.replace('PERSON','{answer}'),o) for o in order])
    return pairs,counts


if __name__=='__main__':
    from zipfile import ZipFile
    root = Path('runs/ray151')
    with ZipFile(root/'hypotheses.zip') as archive:
        seed = json.loads(archive.read('seed.json'))
    pairs,counts = audit(seed,Path('checkpoints/ray-v15.1/teacher.json').read_bytes())
    print(len(pairs),counts)
