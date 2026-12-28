"""Train-only augmentation. Keep the product of mixing (brown) invariant."""
from random import Random
import re

from experiments.prism08_data import ABSTAIN, COLORS, ORD, history, inventory

COLOR = re.compile(r"\b(red|green|purple|yellow|orange)\b", re.I)


def recolor(row, shift):
    names = list(COLORS.values())[:-1]
    mapping = dict(zip(names, names[shift:] + names[:shift]))

    def replace(text):
        return COLOR.sub(lambda m: mapping[m[0].lower()], text)

    return dict(row, text=replace(row["text"]), past=replace(row["past"]),
                objects=list(map(replace, row["objects"])))


def questions(n=2048):
    rng = Random(197)
    for _ in range(n):
        i, j = rng.sample(range(7), 2)
        color = rng.choice(list(COLORS))
        others = [x for x in COLORS if x != color]
        state = [rng.choice(others) * rng.randrange(4) for _ in range(7)]
        state[i] = state[j] = color * rng.randint(1, 3)
        verb = rng.choice(["discard a unit from", "take one unit out of", "drain one from"])
        text = verb + " the " + COLORS[color] + " glass"
        pronoun = verb + rng.choice([" it", " that one", " the same glass"])
        context = history("take one from the " + ORD[i] + " glass", [6, i, i])
        for command, past, target in [(text, "", False), (pronoun, "", False),
                                       (pronoun, context, True), (text, "", True)]:
            if target and not past:
                state[j] = ""
            yield dict(text=command, past=past, objects=inventory(state),
                       label=[6, i, i] if target else [ABSTAIN, -100, -100])


def expanded(train, augment):
    human = [r for r in train if r["kind"] == "alchemy"]
    return train + [recolor(r, k) if augment else r for k in (1, 3) for r in human] + list(questions())
