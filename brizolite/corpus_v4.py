"""Reproducible mixed corpus. See data/nano-v4/SOURCES.md for attribution."""
import csv
import hashlib
import json
import re
from pathlib import Path
from random import Random
from zipfile import ZipFile

from .corpus import ITEMS, NAMES
from .criteria import KNOWN, paired
from .data import validate

ROOT = Path("runs/v4")
HASHES = {
    "reviews.zip": "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
}
# For each independent predicate: false and true clauses, two positive questions, inverse.
RULES = {
    "refund": [
        (["Don't refund me.", "I do not want a refund.", "Keep the payment."],
         ["Please issue a refund.", "I want my money back.", "Refund the payment."],
         ["Does the buyer want a refund?", "Should we return the payment?", "Did they decline a refund?"]),
        (["No replacement needed.", "Don't send a new one.", "I do not want a replacement."],
         ["Replace it, please.", "I'd like a new one.", "I need a replacement."],
         ["Should we replace it?", "Do they want another unit?", "Did they reject a replacement?"])],
    "schedule": [
        (["Not a video call.", "Meet in the office.", "In person only."],
         ["Join by video.", "Online only.", "We will meet remotely."],
         ["Is it a virtual meeting?", "Will they use video?", "Will they meet in person?"]),
        (["Tuesday, not Monday.", "On Wednesday.", "This Friday."],
         ["On Monday.", "Monday, not Friday.", "Next Monday."],
         ["Is Monday the meeting day?", "Is it set for Monday?", "Is it on a day other than Monday?"])],
    "permission": [
        (["No editing allowed.", "Editing is not permitted.", "Changes blocked."],
         ["You may edit.", "Edits allowed.", "Modifications permitted."],
         ["Are edits allowed?", "Can changes be made?", "Are edits prohibited?"]),
        (["No sharing.", "You cannot share.", "Sharing is forbidden."],
         ["You may share.", "Sharing allowed.", "Distribution permitted."],
         ["Is sharing permitted?", "Can others receive a copy?", "Is sharing prohibited?"])],
    "availability": [
        (["Out of stock.", "No units left.", "Not in stock."],
         ["Stock available.", "Units remaining.", "Not sold out."],
         ["Are any units left?", "Is there stock?", "Has the item sold out?"]),
        (["Delivery costs $7.", "Shipping isn't free.", "Delivery fee applies."],
         ["No shipping charge.", "Free delivery.", "Shipping costs nothing."],
         ["Is delivery free?", "Is shipping included?", "Is there a delivery charge?"])],
    "delivery": [
        (["Not delivered yet.", "Still on the way.", "Awaiting delivery."],
         ["Package received.", "Delivery complete.", "It has arrived."],
         ["Did the parcel arrive?", "Was delivery completed?", "Is delivery still pending?"]),
        (["Not paid yet.", "Payment outstanding.", "Unpaid."],
         ["Payment complete.", "Paid.", "No balance due."],
         ["Has payment been made?", "Is the bill settled?", "Is payment outstanding?"])],
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.casefold())


def record(uid, task, text, q, answer, origin, split="train"):
    return dict(id=uid, source=uid, version=1, state=text, edit="base", template=task,
                questions={task:q}, gold={task:answer}, split=split, novel=False,
                licence="Apache-2.0" if origin=="contrast" else "CC-BY-4.0",
                annotator=origin, evidence={}, null_reason=None)


def binary(rule, answer, definition=False):
    if definition:
        return (dict(type="choice", instructions="Select the applicable description.",
                     criteria={"yes":"Yes: "+rule, "no":"No: "+rule}, open_set=False),
                "yes" if answer else "no")
    return (dict(type="noul", instructions=rule, criteria={"true":"Yes","false":"No"},
                 open_set=False), str(answer).lower())


def contrast(seen):
    rng = Random("brizolite-contrast-v4")
    for task in KNOWN:
        rules = RULES[task]
        for i in range(375):
            for _ in range(500):
                intro = f"{rng.choice(NAMES)} / {rng.choice(ITEMS)}: "
                forms = [rng.randrange(3), rng.randrange(3)]
                order = rng.sample([0,1], 2)
                states = [intro+" ".join(rules[j][(bits>>j)&1][forms[j]] for j in order)
                          for bits in range(4)]
                if not any(norm(t) in seen for t in states):
                    break
            else:
                raise RuntimeError("exhausted combinations")
            for bits, text in enumerate(states):
                seen.add(norm(text))
                for j, (_, _, queries) in enumerate(rules):
                    truth = bool((bits>>j)&1)
                    for inverse in (0, 1):
                        question = queries[2 if inverse else i%2]
                        q, gold = binary(question, truth ^ bool(inverse), i%4 >= 2)
                        uid = f"contrast-{task}-{i}-{bits}-{j}-{inverse}"
                        row = record(uid, task, text, q, gold, "contrast")
                        row.update(source=f"contrast-{task}-{i}", edit=f"{bits}-{j}-{inverse}")
                        if row["edit"] == "0-0-0":
                            row["edit"] = "base"
                        yield row


def real(raw, seen):
    rng = Random("brizolite-real-v4")
    for name, digest in HASHES.items():
        if hashlib.sha256((raw/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source revision: {name}")
    # Reserve normalized official test texts before sampling training examples.
    for split, limit in [("test", 500), ("train", 8000)]:
        with (raw/f"{split}.csv").open(newline="") as f:
            rows = list(enumerate(csv.DictReader(f)))
        categories = sorted({r["category"] for _, r in rows})
        rng.shuffle(rows)
        count = 0
        for idx,r in rows:
            text, label = r["text"].strip(), r["category"]
            key = norm(text)
            if not key or key in seen or len(text)>135:
                continue
            seen.add(key)
            if count >= limit:
                continue
            distractor = rng.choice([c for c in categories if c != label])
            options = [label, distractor]
            rng.shuffle(options)
            q = dict(type="choice", instructions="Which intent fits the message?",
                     criteria={str(i):c.replace("_"," ") for i,c in enumerate(options)}, open_set=False)
            yield record(f"bank-{split}-{idx}", "banking", text, q, str(options.index(label)),
                         "BANKING77", split)
            count += 1
        assert count == limit
    with ZipFile(raw/"reviews.zip") as archive:
        for domain in ("amazon_cells","imdb","yelp"):
            lines = archive.read(f"sentiment labelled sentences/{domain}_labelled.txt").decode().strip().split("\n")
            indexed = list(enumerate(lines))
            rng.shuffle(indexed)
            counts = [0,0]
            for idx, line in indexed:
                text, value = line.strip().rsplit("\t", 1)
                text = text.strip()
                y = int(value)
                if counts[y] >= 390 or len(text)>165 or not norm(text) or norm(text) in seen:
                    continue
                seen.add(norm(text))
                split = "test" if counts[y]<50 else "train"
                counts[y] += 1
                q = dict(type="choice", instructions="Classify the review sentiment.",
                         criteria={"0":"Negative", "1":"Positive"}, open_set=False)
                yield record(f"review-{domain}-{idx}", "reviews", text, q, value,
                             "UCI-"+domain, split)
            assert counts == [390,390], (domain, counts)


def base(split):
    return [json.loads(s) for s in Path(f"data/nano/{split}.jsonl").read_text().splitlines()]


def build():
    train = base("train")+list(paired("train"))
    reserved = base("dev")+base("test")
    for part in ("dev","control","reword","transfer"):
        reserved.extend(paired(part))
    seen = {norm(r["state"]) for r in train+reserved}
    test = []
    for row in real(ROOT/"raw", seen):
        (test if row["split"]=="test" else train).append(row)
    train.extend(contrast(seen))
    assert len(train)==50000 and len(test)==800
    assert len({r["id"] for r in train+test}) == 50800
    assert not {norm(r["state"]) for r in train} & {norm(r["state"]) for r in reserved+test}
    for split, rows in (("train", train), ("real", test)):
        path = ROOT/f"{split}.jsonl"
        with path.open("w") as out:
            for row in rows:
                validate(row)
                print(json.dumps(row, ensure_ascii=False), file=out)
        print(path, len(rows), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
