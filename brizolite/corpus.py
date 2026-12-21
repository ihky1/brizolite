"""Deterministic English synthetic curriculum. One question per record."""
import json
from pathlib import Path
from random import Random

from .data import NULL, validate

TRAIN = "route sentiment threshold status relevance intent count time priority attribute".split()
TRANSFER = "chronology coreference consistency".split()
NAMES = "Ada Omar Yuki Finn Nina Paz Rosa Lee Diego Mona Suki David Sam Lin Eva Noah".split()
ITEMS = "radio ticket tablet lamp watch camera kettle monitor chair desk printer router keyboard backpack phone charger".split()


def sample(task, rng):
    name, other = rng.sample(NAMES, 2)
    item, second, third = rng.sample(ITEMS, 3)
    a, b = rng.sample(range(1, 100), 2)
    i = rng.randrange(3)
    flag = rng.randrange(2)
    # Returned gold is an index into semantic definitions, never a prompt label.
    if task == "route":
        phrase = rng.choice([("charged twice", "payment failed"), ("locked out", "cannot log in"),
                             ("parcel lost", "delivery late"), ("change my avatar", "edit profile photo")])
        idx = ["charged twice", "locked out", "parcel lost", "change my avatar"].index(phrase[0])
        return (f"{name}, order {a}: {rng.choice(phrase)}.", "Which team handles this issue?",
                ["Billing and payments", "Account access", "Shipping and delivery"], idx, "open")
    if task == "sentiment":
        word = rng.choice([["terrible", "awful", "disappointing"], ["average", "ordinary", "okay"],
                           ["excellent", "amazing", "wonderful"]][i])
        return f'{name} rated the {item} "{word}".', "Rate the sentiment.", ["Negative","Neutral","Positive"], i, "score"
    if task == "threshold":
        return f"{name} has {a} points.", f"Does the balance exceed {b} points?", None, int(a>b), "noul"
    if task == "status":
        status = rng.choice([["pending","awaiting review"],["approved","accepted"],["declined","denied"]][i])
        return f"{name}'s request for a {item} (case {a}) was {status}.", "What is the decision?", ["Undecided","Granted","Rejected"], i, "choice"
    if task == "relevance":
        query = item if flag else second
        return f"{name} published guide {a} to repairing a {item}.", f"Is this about {query} repair?", None, flag, "noul"
    if task == "intent":
        action = rng.choice([["buy","purchase"],["send back","return"],["fix","repair"]][i])
        return f"{name}: How can I {action} this {item}?", "Identify the intent.", ["Purchase","Return","Repair"], i, "choice"
    if task == "count":
        return f"{name} packed {a} units and {other} packed {b} more.", "How many units in total?", [str(a+b),str(a+b+1),str(max(a,b))], 0, "choice"
    if task == "time":
        hour = rng.randrange(24)
        return f"{name} scheduled job {a} at {hour:02}:{rng.randrange(60):02}.", "Which time range contains the start?", ["00:00–11:59","12:00–17:59","18:00–23:59"], int(hour>=12)+int(hour>=18), "choice"
    if task == "priority":
        when = rng.choice([["no rush","whenever convenient"],["this week","within seven days"],["immediately","right now"]][i])
        return f"{name} needs a {item} {when}.", "Rate urgency.", ["No deadline","Within a week, not immediate","Immediate"], i, "score"
    if task == "attribute":
        return f"{name} borrowed the {item}. {other} borrowed the {second}.", f"What did {[name,other][flag]} borrow?", [item,second,third], flag, "choice"
    if task == "chronology":
        link = ["after","before"][flag]
        return f"{name} arrived {link} {other} at gate {a}.", "Who arrived first?", [name,other], 1-flag, "choice"
    if task == "coreference":
        obj = [item,second][flag]
        return f"{name} inspected the {obj}. It was broken.", "What does 'It' refer to?", [item,second], flag, "choice"
    if task == "consistency":
        return f"{name} owns exactly {a} books. {name} owns exactly {a if flag else b} books at that same instant.", "Can both statements be true?", None, flag, "noul"
    raise ValueError(task)


def records():
    seen = set()
    for task in TRAIN + TRANSFER:
        rng = Random("brizolite-v1/" + task)
        for n in range(550 if task in TRAIN else 100):
            split = ("train" if n < 500 else "dev") if task in TRAIN else "test"
            for attempt in range(1000):
                state, prompt, definitions, y, kind = sample(task, rng)
                if state not in seen:
                    seen.add(state)
                    break
            else:
                raise RuntimeError(task)
            if kind == "noul":
                options = [("false","No"),("true","Yes")]
            else:
                options = [(f"c{k}", d) for k,d in enumerate(definitions)]
            answer = options[y][0] if y < len(options) else NULL
            # Decouple opaque IDs from semantic position.
            if kind in ("choice", "open"):
                ids = rng.sample([k for k,_ in options],len(options))
                options = list(zip(ids, definitions))
                if answer != NULL:
                    answer = ids[y]
            rng.shuffle(options)
            q = dict(type="choice" if kind=="open" else kind, instructions=prompt,
                     criteria=dict(options), open_set=kind=="open")
            if kind == "score":
                q["values"] = {f"c{i}":i for i in range(3)}
            uid = f"{task}-{n:04d}"
            row = dict(version=1, id=uid, source=uid, template=task, edit="base",
                       split=split, novel=task in TRANSFER, licence="Apache-2.0",
                       annotator="rules-v1", state=state, questions={task:q}, gold={task:answer},
                       evidence={}, null_reason="out_of_scope" if answer==NULL else None)
            validate(row)
            yield row


if __name__ == "__main__":
    root = Path("data/nano")
    root.mkdir(parents=True, exist_ok=True)
    rows = list(records())
    for split in ("train","dev","test"):
        with (root/f"{split}.jsonl").open("w") as out:
            for row in rows:
                if row["split"] == split:
                    print(json.dumps(row,ensure_ascii=False), file=out)
