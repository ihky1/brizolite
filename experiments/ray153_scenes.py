"""Role reversals with withheld lexical domains and two wordings per answer."""
from experiments.ray151_data import NAMES,Random

TRAIN = {
    'negation': [
        ('{} did not refuse to sign, but {} did.', 'did not refuse to sign','refused to sign'),
        ('Neither delegate was late, but only {} spoke. {} remained silent.', 'did not remain silent','did not speak'),
        ('{} showed up despite the rain. {} never arrived.', 'was not absent','was absent')],
    'ambiguity': [
        ('{} and {} met. The former brought the map.', 'brought the map','was mentioned last'),
        ('{} phoned {}. The caller was upset.', 'was upset','received the call'),
        ('{} wrote to {}. The recipient smiled.', 'wrote the message','smiled')],
    'causality': [
        ('{} pushed the switch, causing {} to jump.', 'triggered the reaction','reacted to the switch'),
        ('{} convinced {} to resign.', 'caused the resignation','resigned'),
        ('{} was stopped because {} raised an alarm.', 'was stopped','caused the stop')]}
TEST = {
    'negation':('Only {} failed to reject the proposal. {} explicitly rejected it.',
                'did not reject the proposal','was the one who did not reject it',0),
    'ambiguity':('{} met {} at a workshop. The latter carried a camera.',
                 'carried a camera','had the camera',1),
    'causality':('A signal from {} led {} to start the engine.',
                 'initiated the chain of events','sent the signal',0),
    'uncertain':('{} and {} waited outside. One of them called a taxi. No one saw which one.',
                 'called a taxi','ordered the taxi',None)}


def training(n=4096):
    rng = Random(153)
    people = [a+' '+b for a in 'Ben Alice Kim Uma Arlo Reed Tom Lina Jae Asa Chris Ana'.split()
              for b in 'Li Doe Fox Hunt Hall Hill Young May Rose Tan Bell Gray'.split()]
    scenes = [(k,*t) for k,v in TRAIN.items() for t in v]
    for i in range(n):
        k,text,first,second = scenes[i%len(scenes)]
        a,b = rng.sample(people,2)
        opts = rng.sample([a,b],2)
        role = rng.randrange(2)
        q = rng.choice(['Who ','Which person '])+(first,second)[role]+'?'
        yield k,text.format(a,b),q,opts,opts.index((a,b)[role])
        if i%4==0:
            opts = rng.sample([a,b,'Cannot be determined'],3)
            yield 'uncertain',f'Either {a} or {b} left a message. The sender is unknown.', 'Who left a message?',opts,opts.index('Cannot be determined')


def probe():
    rng = Random(153)
    for k,(template,q,p,role) in TEST.items():
        for i,a in enumerate(NAMES):
            b = NAMES[(i+3)%len(NAMES)]
            opts = rng.sample([a,b],2)
            if role is None:
                opts = rng.sample([a,b,'Cannot be determined'],3)
            for x,y in [(a,b),(b,a)]:
                target = 'Cannot be determined' if role is None else (x,y)[role]
                for question in ('Who '+q+'?', 'Which person '+p+'?'):
                    yield k,template.format(x,y),question,opts,opts.index(target)
