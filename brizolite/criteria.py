"""Paired questions with a balanced 2x2 truth table per family and channel."""
from random import Random

from .corpus import ITEMS, NAMES
from .data import validate

KNOWN = ("refund", "schedule", "permission", "availability", "delivery")
NOVEL = ("spatial", "membership", "matching")
# Each column has a training wording and an unseen wording.
RULES = {
    "refund": (("Does the author ask for a refund?", "Is money back requested?"),
               ("Does the author ask for a replacement?", "Is a new unit requested?")),
    "schedule": (("Is this an online meeting?", "Will they meet remotely?"),
                 ("Is the meeting on Monday?", "Does it take place on the first weekday?")),
    "permission": (("Can the user edit files?", "May the user modify a file?"),
                   ("Can the user share files?", "May the user distribute a file?")),
    "availability": (("Is the product in stock?", "Is inventory available?"),
                     ("Is shipping free?", "Is delivery included at no cost?")),
    "delivery": (("Was the order delivered?", "Has the package arrived?"),
                 ("Was the order paid for?", "Did the customer settle the bill?")),
}


def example(task, a, b, rng, paraphrase):
    name = rng.choice(NAMES)
    x, y, z, w = rng.sample(ITEMS, 4)
    if task == "spatial":
        return (f"The {x} is {'left' if a else 'right'} of the {y}. "
                f"The {z} is {'above' if b else 'below'} the {y}.",
                [f"Is the {y} right of the {x}?", f"Is the {y} below the {z}?"])
    if task == "membership":
        items = [x if a else z, y if b else w]
        rng.shuffle(items)
        return (f"{name}'s complete packing list: {', '.join(items)}.",
                [f"Is the {item} on the list?" for item in (x, y)])
    if task == "matching":
        return (f"{name} filed two pairs: ({x}, {x if a else z}), ({y}, {y if b else w}).",
                ["Are the first two entries identical within pair one?",
                 "Are the two entries identical within pair two?"])
    intro, first, second = {
        "refund": (f"{name} about the {x}", ("No refund, please.", "Please refund me."),
                   ("Do not replace it.", "Send me a replacement.")),
        "schedule": (f"{name}'s {x} review", ("In person.", "Video call."),
                     ("Tuesday.", "Monday.")),
        "permission": (f"{name}'s {x} folder", ("Editing disabled.", "Editing enabled."),
                       ("Sharing disabled.", "Sharing enabled.")),
        "availability": (f"{name}'s {x} store", ("Sold out.", "In stock."),
                         ("Shipping costs $5.", "Free shipping.")),
        "delivery": (f"{name}'s {x} order", ("Still in transit.", "Delivered."),
                     ("Payment pending.", "Paid in full.")),
    }[task]
    parts = [first[a], second[b]]
    rng.shuffle(parts)
    return intro + ": " + " ".join(parts), [r[paraphrase] for r in RULES[task]]


def paired(split):
    # Independently partition the base states, before producing the two edits.
    plan = {"train": (0, 496), "dev": (496, 576), "reword": (576, 656), "control": (576, 656),
            "transfer": (0, 160)}
    start, stop = plan[split]
    for task in NOVEL if split == "transfer" else KNOWN:
        rng = Random("v2/" + task)
        seen = set()
        for i in range(stop):
            a, b = bool(i & 1), bool(i & 2)
            for _ in range(1000):
                state, rules = example(task, a, b, rng, split == "reword")
                if state not in seen:
                    seen.add(state)
                    break
            else:
                raise RuntimeError(task)
            if i < start:
                continue
            source = f"{task}-{i}"
            definition = bool(i & 4)
            for edit, rule, truth in zip(("base", "change"), rules, (a, b)):
                if definition:
                    q = dict(type="choice", instructions="Select the applicable description.",
                             criteria={"yes": "Yes: " + rule, "no": "No: " + rule}, open_set=False)
                    gold = "yes" if truth else "no"
                else:
                    q = dict(type="noul", instructions=rule, criteria={"true":"Yes","false":"No"},
                             open_set=False)
                    gold = str(truth).lower()
                row = dict(id=source+"/"+edit, source=source, version=1, state=state,
                           edit=edit, template=task, questions={task:q}, gold={task:gold},
                           channel="definition" if definition else "instruction",
                           split=split if split in ("train", "dev") else "test",
                           novel=task in NOVEL, licence="Apache-2.0", annotator="paired-v2",
                           evidence={}, null_reason=None)
                validate(row)
                yield row


if __name__ == "__main__":
    import json
    from pathlib import Path

    root = Path("runs/v2/data")
    root.mkdir(exist_ok=True, parents=True)
    for name in ("train", "dev", "control", "reword", "transfer"):
        with (root / f"{name}.jsonl").open("w") as out:
            if name in ("train", "dev"):
                out.write(Path(f"data/nano/{name}.jsonl").read_text())
            for row in paired(name):
                print(json.dumps(row, ensure_ascii=False), file=out)
