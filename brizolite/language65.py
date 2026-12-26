"""Equivalent English requests over two facts, split by topic and wording."""
from itertools import product
from random import Random

from .binding import TRAIN
from .data import validate

CAL = {
    "tickets": ("ticket voucher pass coupon permit license","valid","expired"),
    "power": ("phone tablet laptop watch headset camera","charged","dead"),
    "space": ("desk seat booth table bench cubicle","reserved","free"),
    "places": ("library bakery pharmacy store cinema gym","busy","quiet"),
}
TEST = {
    "travel": ("bus train ferry tram shuttle coach","late","on time"),
    "media": ("film trailer clip episode concert show","live","recorded"),
    "laundry": ("apron blouse uniform vest dress sock","washed","unwashed"),
    "fixtures": ("window drawer hatch lid cupboard trunk","shut","ajar"),
}
STYLES = {
    "train": [
        ("I just checked. The {x} is {a} and the {y} is {b}.","Could you tell me if the {z} is {p}?"),
        ("As of now, the {x} is {a}. As for the {y}, it's {b}.","Is it true that the {z} is {p}?"),
        ("The {x} is {a}. The {y}, meanwhile, is {b}.","Can you confirm the {z} is {p}?"),
        ("Here's the latest on both. The {x} is {a}, and the {y} is {b}.","Would it be correct to say the {z} is {p}?"),
        ("I found the {x} {a} and the {y} {b}.","Does that mean the {z} is {p}?"),
        ("The {x} is {a}. I also checked the {y}. It's {b}.","What about the {z}? Is it {p}?"),
        ("Just so you know, the {x} is {a}. The {y} is {b}.","Is the {z} currently {p}?"),
        ("I've got an update. The {x} is {a} and the {y} is {b}.","From what you've heard, is the {z} {p}?"),
    ],
    "cal": [
        ("A quick check shows the {x} is {a}. The {y} is {b}.","Did I get this right? The {z} is {p}."),
        ("The {x} is {a}. Someone checked the {y} too and it's {b}.","Based on this update, is the {z} {p}?"),
        ("According to the report, the {x} is {a} and the {y} is {b}.","Does the report say the {z} is {p}?"),
        ("Right now the {x} is {a}, and the {y} is {b}.","Can I assume the {z} is {p}?"),
    ],
    "test": [
        ("I asked about the {x} and was told it's {a}. The {y} is {b}.","Have I understood correctly that the {z} is {p}?"),
        ("Someone checked both for me. The {x} turned out to be {a} and the {y} {b}.","So the {z} is {p}, right?"),
        ("We know two things. The {x} is {a}. For the {y}, the status is {b}.","Do we know the {z} to be {p}?"),
        ("Word just came in that the {x} is {a}. I also heard the {y} is {b}.","Going by that, would you describe the {z} as {p}?"),
    ],
}


def examples(split="train",plain=False):
    topics = {"train":TRAIN,"cal":CAL,"test":TEST}[split]
    for topic,(words,yes,no) in topics.items():
        rng = Random("65/"+topic)
        pairs = [(x,y) for x in words.split() for y in words.split() if x!=y]
        styles = STYLES[split]
        for i,(x,y) in enumerate(rng.sample(pairs,25 if split=="train" else 20)):
            for a,b in product((False,True),repeat=2):
                for z,truth in ((x,a),(y,b)):
                    source = f"{split}-{topic}-{i}-{int(a)}{int(b)}-{z}"
                    for j in range(2):
                        state,q = styles[(i+j*2)%len(styles)]
                        if plain:
                            state,q = "The {x} is {a}. The {y} is {b}.","Is the {z} {p}?"
                        text = state.format(x=x,y=y,a=yes if a else no,b=yes if b else no)
                        query = dict(type="noul",instructions=q.format(z=z,p=yes),
                                     criteria={"true":"Yes","false":"No"},open_set=False)
                        row = dict(id="lang65-"+source+f"-{j}",source=source,domain=topic,
                                   version=1,state=text,questions={"logic":query},gold={"logic":str(truth).lower()},
                                   template="logic",edit=str(j),novel=split!="train",split=split,
                                   annotator="language65",licence="Apache-2.0",evidence={},null_reason=None)
                        validate(row)
                        yield row
