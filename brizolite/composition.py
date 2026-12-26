"""Controlled conjunction/disjunction transfer with two distractors per state."""
from itertools import combinations
from random import Random

from .data import validate

COLORS = "red blue green yellow orange purple white black pink brown".split()
ROOMS = "kitchen hallway garage bedroom studio bathroom office attic basement lobby".split()
HELD = set(zip(COLORS[::2], COLORS[1::2]))
TRAIN = [p for p in combinations(COLORS,2) if p not in HELD]


def generate(split="train", atomic=False):
    """Four questions per world. Counterbalance every target truth assignment."""
    if split not in ("train","pairs","wording","rooms","nested"):
        raise ValueError(split)
    rng = Random(600 if split=="train" else 601)
    names = ROOMS if split=="rooms" else COLORS
    pairs = TRAIN if split=="train" else list(zip(names[::2], names[1::2]))
    seen = set()
    # Reserve entire unordered four-light sets, even across permutations of facts.
    sets = list(combinations(sorted(names),4))
    reserved = set(Random(660).sample(sets,60))
    for pair in pairs:
        for i in range(40 if split=="train" else 80):
            a,b = bool(i&1),bool(i&2)
            # Every world contains two lights on and two off. No counting shortcut.
            for _ in range(5000):
                x,y = rng.sample(pair,2)
                u,v = rng.sample([k for k in names if k not in pair],2)
                if (tuple(sorted((x,y,u,v))) in reserved) != (split!="train"):
                    continue
                facts = [(x,a),(y,b),(u,not a),(v,not b)]
                rng.shuffle(facts)
                text = " ".join(f"The {k} light is {'on' if flag else 'off'}." for k,flag in facts)
                if text not in seen:
                    seen.add(text)
                    break
            else:
                raise RuntimeError("Insufficient worlds")

            def single(k):
                return f"Is the {k} light on?"
            queries = [(single(x),a),(single(y),b)]
            if atomic:
                queries += [(single(u),not a),(single(v),not b)]
            elif split=="wording":
                queries += [(f"Are the {x} and {y} lights both lit?",a and b),
                            (f"Is either the {x} or the {y} light lit, or both?",a or b)]
            elif split=="nested":
                queries += [(f"Is the {x} light on and the {y} light off?",a and not b),
                            (f"Is the {x} light on or the {y} light off (or both)?",a or not b)]
            else:
                queries += [(f"Are both the {x} light and the {y} light on?",a and b),
                            (f"Is at least one of the two lights ({x}, {y}) on?",a or b)]
            source = f"logic-{split}-{pair[0]}-{pair[1]}-{i}"
            for j,(question,truth) in enumerate(queries):
                q = dict(type="noul",instructions=question,criteria={"true":"Yes","false":"No"},open_set=False)
                row = dict(id=f"{source}/{j}",source=source,version=1,state=text,
                           questions={"logic":q},gold={"logic":str(truth).lower()},
                           template="logic",edit="base",novel=split!="train",
                           split="train" if split=="train" else "test",pair=pair,
                           annotator="logic-v6",licence="Apache-2.0",evidence={},null_reason=None)
                validate(row)
                yield row
