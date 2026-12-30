"""Constrained claim generation with inverse transforms and conservative fallback."""
import re
import numpy as np
from experiments.ray15_format import compatibility

PATTERNS = [
    r'Who ((?!(?:does|did|do) (?!not ))[^?]+)',
    r'Which (?:person|individual|participant|student|worker|candidate) (.+)',
    r'What is (the .+)',
    r'Which (\w+) (?:best )?(describes .+|fits .+|matches .+)',
    r'(Is|Are|Was|Were) (it|she|he|they|the \w+|this \w+) (.+)',
]
WORDS = 'who what which is are was were did do does person individual participant student worker candidate the this it she he they how where why'.split()


def attributes(q):
    tokens = q.lower().split()
    return [1.]+[float(tokens[i:i+1]==[w]) for i in range(3) for w in WORDS]


def lessons():
    rows = []
    for noun in ['person','individual','student','worker','candidate','participant']:
        for verb in ['arrived','left','stayed','went home','was paid','did not attend','joined last','was invited']:
            rows.extend([('Who '+verb+'?',1),('Which '+noun+' '+verb+'?',2),
                         ('What is the role of this '+noun+'?',3),
                         ('Which category describes this '+noun+'?',4),
                         ('Which action fits the situation?',4),
                         ('Is the '+noun+' ready?',5),('Was she involved?',5),
                         ('Are they available?',5),('Were they ready?',5),
                         ('Does the '+noun+' understand?',0),('Why did she leave?',0),
                         ('Who did they ask?',0),('What did the '+noun+' want?',0),
                         ('How is this related?',0),('Where is the '+noun+'?',0)])
    return rows


def train_templates():
    rows = lessons()
    x = np.array([attributes(q) for q,k in rows])
    y = np.eye(6)[[k for q,k in rows]]
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)


def parse(q,k):
    if not 1<=k<=len(PATTERNS):
        return None
    return re.fullmatch(PATTERNS[k-1],q.strip().removesuffix('?'))


def render(q,a,k):
    match = parse(q,k)
    if not match:
        return None
    if k in (1,2):
        return f'{a} {match[1]}.'
    if k==3:
        return f'{match[1].capitalize() if match[1].islower() else match[1]} is {a}.'
    if k==4:
        return f'The {match[1]} that {"best " if " best " in q else ""}{match[2]} is {a}.'
    if a not in ('Yes','No'):
        return None
    clause = f'{match[2]} {match[1].lower()} {match[3]}'
    return ('It is true that ' if a=='Yes' else 'It is false that ')+clause+'.'


def equivalent(q,a,k,claim):
    """Check role, scope, polarity and slot preservation for supported forms only."""
    match = parse(q,k)
    if not match or not claim or not claim.endswith('.') or '?' in q.rstrip('?'):
        return False
    if re.search(r'\b(unless|except|neither|nor|either)\b',q,re.I):
        return False
    if k==5:
        if a not in ('Yes','No') or re.search(r"\b(not|never|no)\b|n't",q,re.I):
            return False
        marker = 'It is true that ' if a=='Yes' else 'It is false that '
        if not claim.startswith(marker):
            return False
        parts = claim[len(marker):-1].split(' ')
        n = len(match[2].split())
        if len(parts)<=n:
            return False
        restored = ' '.join([parts[n].capitalize(),*parts[:n],*parts[n+1:]])
        return restored==q.strip().removesuffix('?')
    if a in ('Yes','No'):
        return False
    if k in (1,2):
        return claim.startswith(a+' ') and claim[len(a)+1:-1]==match[1]
    if not claim.endswith(' is '+a+'.'):
        return False
    obj = claim[:-len(' is '+a+'.')]
    if k==3:
        return obj.casefold()==match[1].casefold()
    return obj.replace('The ','Which ',1).replace(' that ',' ',1)==q.strip().removesuffix('?')


def proposal(d,q,opts,k):
    claims = [render(q,a,k) for a in opts]
    if not all(equivalent(q,a,k,s) for a,s in zip(opts,claims)):
        return [compatibility(d,q,a) for a in opts],0
    return [
            f'Context: {d}\nStatement: {s}\nDoes this statement make sense given the context? Answer Yes or No only.'
            for a,s in zip(opts,claims)],k


def compile_claims(d,q,opts,matrix):
    k = int((np.asarray(attributes(q))@matrix).argmax())
    return proposal(d,q,opts,k)
