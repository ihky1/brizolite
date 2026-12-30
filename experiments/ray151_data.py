"""Two matched contexts, two formulations. Evaluation uses disjoint names and templates."""
from random import Random
from itertools import product
from pathlib import Path
import json
from hashlib import sha256

ROOT = Path('runs/ray151')
OUT = Path('checkpoints/ray-v15.1')
TRAIN = {
    'order': [('{} arrived earlier than {}.', 'arrived first'), ('{} left after {}.', 'left last'),
              ('{} was ahead of {} in the race.', 'was in front'), ('{} joined before {}.', 'joined first')],
    'cause': [('{} made {} laugh.', 'caused the laughter'), ('{} was helped by {}.', 'received help'),
              ('{} inspired {} to work.', 'inspired the other person'), ('{} was delayed by {}.', 'was delayed')],
    'negation': [('Only {} attended the concert, not {}.', 'attended the concert'),
                 ('{} stayed home but {} went out.', 'did not go out'),
                 ('{} declined the offer while {} accepted it.', 'did not accept the offer'),
                 ('{} signed the form, but {} did not.', 'signed the form')],
    'binding': [('{} borrowed the book from {}.', 'received the book'), ('{} was paid by {}.', 'got the money'),
                ('{} lent the pen to {}.', 'owned the pen'), ('{} handed the ticket to {}.', 'gave away the ticket')]}
TEST = {
    'order': ('{} checked in after {} at the airport.', 'checked in earlier','was the first to check in',1),
    'cause': ('A warning from {} prompted {} to evacuate.', 'issued the warning','caused the evacuation by warning the other person',0),
    'negation': ('The only absent juror was {}. {} attended the hearing.', 'was not absent','was present at the hearing',1),
    'binding': ('{} sold a violin to {} yesterday.', 'bought the violin','became the new owner of the violin',1)}
NAMES = 'Mira Theo Lena Oleg Petra Luis Ivan Seth Alma Rina Otto Erik Jade Rosa Cleo Finn Kira Tess Nora Axel'.split()


def probe():
    rng = Random(151)
    for task,(text,q,p,role) in TEST.items():
        for i,a in enumerate(NAMES):
            b = NAMES[(i+7)%len(NAMES)]
            opts = rng.sample([a,b],2)
            for x,y in [(a,b),(b,a)]:
                for question in ('Who '+q+'?', 'Which person '+p+'?'):
                    yield task,text.format(x,y),question,opts,opts.index((x,y)[role])


def synthetic(count):
    rng = Random(151)
    people = [a+' '+b for a,b in product('Amy Joe Ray Will Sam Pat Kim Tim Ann Beth Sara Jack Max Ed Mia Tom'.split(),
              'Black Lane Cook Yang Li Hill Green Stone Hall Bell West Jones Cross White Ross King'.split())]
    templates = [(k,t,p) for k,v in TRAIN.items() for t,p in v]
    seen = set()
    for i in range(count):
        while True:
            k,t,p = templates[i%len(templates)]
            a,b = rng.sample(people,2)
            lead = rng.choice(['Who ','Which person ','Which individual '])
            if (t,a,b,lead) not in seen:
                break
        seen.add((t,a,b,lead))
        opts = rng.sample([a,b],2)
        flip = (i//len(templates))%2
        predicate = INVERSE[i%len(templates)] if flip else p
        yield k,t.format(a,b),lead+predicate+'?',opts,opts.index(b if flip else a)

INVERSE = ['arrived last','left first','was behind','joined last',
           'laughed','provided help','was inspired','caused the delay',
           'did not attend the concert','went out','accepted the offer','did not sign the form',
           'lent the book','paid the money','borrowed the pen','received the ticket']
