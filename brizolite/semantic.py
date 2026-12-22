"""One edited proposition, one untouched proposition, two questions per state."""
from random import Random

from .corpus import NAMES, ITEMS
from .criteria import RULES
from .data import validate

# {n} is empty or " not". Templates and questions in the new domains are test-only.
TRAIN = {
    "refund": (("I would{n} like a refund.", "I am{n} asking for reimbursement."),
               ("I would{n} like a replacement.", "I am{n} requesting another unit.")),
    "permission": (("Editing is{n} allowed.", "Users are{n} allowed to modify files."),
                   ("Sharing is{n} allowed.", "Users are{n} allowed to share files.")),
    "schedule": (("We are{n} meeting online.", "The session will{n} be virtual."),
                 ("We are{n} meeting on Monday.", "The session will{n} be on Monday.")),
    "availability": (("This product is{n} in stock.", "Stock is{n} available."),
                     ("Shipping is{n} free.", "There is{n} complimentary delivery.")),
    "delivery": (("The order has{n} arrived.", "The shipment was{n} delivered."),
                 ("The order has{n} been paid for.", "The bill was{n} paid.")),
    "library": (("I did{n} borrow the book.", "The book is{n} on loan to me."),
                ("I did{n} reserve the film.", "The film is{n} reserved for me.")),
    "travel": (("I have{n} booked a flight.", "The flight is{n} booked."),
               ("I have{n} booked a hotel.", "The hotel is{n} booked.")),
    "app": (("The app does{n} support widgets.", "Widgets are{n} supported."),
            ("The app does{n} support exports.", "Exports are{n} supported.")),
    "garden": (("I did{n} water the plants.", "The plants were{n} watered."),
               ("I did{n} mow the lawn.", "The lawn was{n} mowed.")),
    "event": (("Guests may{n} bring food.", "Bringing food is{n} permitted."),
              ("Guests may{n} take photos.", "Taking photos is{n} permitted.")),
}
UNSEEN = {
    "studio": (("The singer did{n} rehearse.", "The singer has{n} rehearsed."),
               ("The drummer did{n} rehearse.", "The drummer has{n} rehearsed.")),
    "kitchen": (("The bread is{n} fresh.", "The loaf is{n} fresh."),
                ("The soup is{n} hot.", "The broth is{n} hot.")),
    "museum": (("The gallery will{n} open at noon.", "The gallery does{n} open at noon."),
               ("The cafe will{n} open at noon.", "The cafe does{n} open at noon.")),
}
QUESTIONS = {
    **{k: tuple(p[0] for p in pair) for k, pair in RULES.items()},
    "library": ("Did I borrow a book?", "Did I reserve a film?"),
    "travel": ("Is a flight booked?", "Is a hotel booked?"),
    "app": ("Are widgets supported?", "Does it support exports?"),
    "garden": ("Did I water the plants?", "Did I mow the lawn?"),
    "event": ("Is food allowed?", "Is photography allowed?"),
    "studio": ("Did the singer rehearse?", "Did the drummer rehearse?"),
    "kitchen": ("Is the bread fresh?", "Is the soup hot?"),
    "museum": ("Does the gallery open at noon?", "Does the cafe open at noon?"),
}


def quartets(held_out=False):
    """Emit positive/negative × edited/untouched, in that exact order."""
    rng = Random(501 if held_out else 500)
    for task, templates in (UNSEEN if held_out else TRAIN).items():
        # Randomize independently per task and keep evaluation prefixes disjoint.
        prefixes = ([f"Case {n}: " for n in range(101,261)] if held_out else
                    [f"{name} / {item}: " for name in NAMES for item in ITEMS[:10]])
        rng.shuffle(prefixes)
        for i, intro in enumerate(prefixes):
            axis, stable, reverse = i % 2, bool(i & 2), bool(i & 4)
            clauses = [rng.choice(t) for t in templates]
            source = f"semantic-{task}-{i}"
            group = []
            for positive in (True, False):
                parts = [clause.format(n="" if (positive if j == axis else stable) else " not")
                         for j, clause in enumerate(clauses)]
                text = intro + " ".join(reversed(parts) if reverse else parts)
                for j in (axis, 1-axis):
                    truth = positive if j == axis else stable
                    q = dict(type="noul", instructions=QUESTIONS[task][j],
                             criteria={"true":"Yes", "false":"No"}, open_set=False)
                    row = dict(id=f"{source}/{len(group)}", source=source, version=1,
                               state=text, questions={task:q}, gold={task:str(truth).lower()},
                               template=task, edit=("base","other","negate","other_after")[len(group)],
                               novel=held_out, split="test" if held_out else "train",
                               annotator="semantic-v5", licence="Apache-2.0", evidence={}, null_reason=None)
                    validate(row)
                    group.append(row)
            yield group
