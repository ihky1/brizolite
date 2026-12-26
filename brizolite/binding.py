"""Factorial object queries with paired target and distractor interventions."""
from itertools import product, permutations
from random import Random

from .data import validate

TRAIN = {
    "doors": ("gate door locker safe cabinet entrance", "locked", "unlocked"),
    "lights": ("lamp bulb lantern spotlight torch flashlight", "on", "off"),
    "devices": ("printer scanner monitor speaker camera router", "connected", "disconnected"),
    "stock": ("shirt coat sweater jacket scarf hat", "available", "sold out"),
    "rooms": ("studio suite office garage room hall", "occupied", "vacant"),
    "boxes": ("box crate bag bottle jar basket", "empty", "full"),
    "mail": ("email note message memo alert letter", "read", "unread"),
    "records": ("file folder report photo document video", "saved", "deleted"),
}
HELD = {
    "plants": ("rose lily tulip daisy orchid violet", "blooming", "dormant"),
    "routes": ("bridge tunnel road path trail highway", "open", "closed"),
    "sports": ("match game race contest tournament practice", "postponed", "scheduled"),
    "tools": ("hammer drill saw wrench shovel rake", "clean", "dirty"),
}


def groups(test=False):
    for topic,(words,yes,no) in (HELD if test else TRAIN).items():
        rng = Random("binding64/"+topic)
        orders = list(permutations(words.split(),4))
        for i,(x,y,u,v) in enumerate(rng.sample(orders,20 if test else 50)):
            order = rng.sample([x,y,u,v],4)
            base = f"binding-{topic}-{i}"
            group = []
            for a,b in product((False,True),repeat=2):
                facts = {x:a,y:b,u:bool(i&1),v:bool(i&2)}
                for extra in (False,True):
                    text = " ".join(f"The {k} is {yes if facts[k] else no}."
                                    for k in order if extra or k in (x,y))
                    for target in (x,y):
                        claim = f"the {target} is {yes}"
                        prompt = (f"Is this true? {claim}.",f"Is {claim}?")[i%2]
                        q = dict(type="noul",instructions=prompt,criteria={"true":"Yes","false":"No"},open_set=False)
                        row = dict(id=f"{base}/{len(group)}",source=base,version=1,state=text,
                                   questions={"logic":q},gold={"logic":str(facts[target]).lower()},
                                   template="logic",edit=str(len(group)),novel=test,split="test" if test else "train",
                                   domain=topic,annotator="binding64",licence="Apache-2.0",evidence={},null_reason=None)
                        validate(row)
                        group.append(row)
            yield group
