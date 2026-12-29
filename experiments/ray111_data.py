"""Balanced comparisons, two facts and two questions per scene."""
from random import Random
from experiments.ray11_contrast import FRAMES

# Each question asks whether the first semantic value exceeds the second.
PATTERNS = [
    ('We own {} chairs. We expect {} guests.','Is there spare seating?','Will somebody have to stand?'),
    ('The file needs {} MB. The drive has {} MB available.','Is the file too large?','Does the file fit?'),
    ('I can walk {} miles. The route covers {} miles.','Is my range sufficient?','Is the route beyond my range?'),
    ('The test takes {} seconds. The timeout is {} seconds.','Will the timeout occur first?','Can the test finish in time?'),
    ('The class starts in {} minutes. Getting there takes {} minutes.','Will I be early if I go now?','Will I be late if I go now?'),
    ('The tank holds {} litres. The order requires {} litres.','Can the tank hold the entire order?','Will the order overflow the tank?'),
    ('The minimum age is {} years. The applicant is {} years old.','Is the applicant too young?','Does the applicant meet the age requirement?'),
    ('Вільних місць {}. Охочих {}.','Чи вистачить місць для всіх?','Комусь забракне місця?'),
    ('На поїздку потрібно {} хв. Залишилось {} хв.','Часу замало?','Ми встигаємо?'),
    ('Hay {} entradas. Somos {} personas.','¿Hay suficientes entradas?','¿Faltan entradas?'),
    ('Il reste {} places. Nous sommes {}.','Avons-nous assez de places ?','Faut-il plus de places ?')]
NAMES = ['Nora','Ivan','Amir','Lina','Kofi','Tess','Ada','Omar','Val','Rei','Marc','Sara']


def generate(count=6144):
    rng = Random(111)
    for i in range(count):
        a,b = rng.sample(NAMES,2)
        lo,mid,hi = sorted(rng.sample(range(1,151),3))
        if i%6==0:
            docs = [f'{u} holds the badge. {v} has the pen.' for u,v in [(a,b),(b,a)]]
            qs = [f'Does {who} have the badge?' for who in (a,b)]
        elif i%6==1:
            docs = [f'{a} collected {v} stars. {b} collected {mid} stars.' for v in (hi,lo)]
            qs = [f'Did {who} collect more stars than {other}?' for who,other in [(a,b),(b,a)]]
        else:
            if i%6==2:
                frame,q,r = rng.choice(rng.choice(FRAMES[:3])).split('|')
            else:
                frame,q,r = rng.choice(PATTERNS)
            rev = rng.choice([False,True]) and '. ' in frame
            if rev:
                left,right = frame.split('. ',1)
                docs = [right.format(mid)+' '+left.format(v)+'.' for v in (hi,lo)]
            else:
                docs = [frame.format(v,mid) for v in (hi,lo)]
            qs = [q,r]
        yield [(d,q) for d in docs for q in qs]
