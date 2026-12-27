"""Finite order simulator and deterministic language splits. English, synthetic."""
import gzip
import json
import random
from itertools import product
from pathlib import Path

from .language import EXTRA, FRAMES

FIELDS = ("order", "payment", "parcel", "refund", "speed", "address", "gift", "alerts", "invoice")
STAGES = [
    ("open", "unpaid", "waiting", "none"),
    ("open", "paid", "waiting", "none"),
    ("open", "paid", "packed", "none"),
    ("open", "paid", "shipped", "none"),
    ("complete", "paid", "delivered", "none"),
    ("complete", "paid", "returning", "none"),
    ("complete", "paid", "returned", "pending"),
    ("complete", "refunded", "returned", "issued"),
    ("cancelled", "unpaid", "stopped", "none"),
    ("cancelled", "paid", "stopped", "pending"),
    ("cancelled", "refunded", "stopped", "issued"),
]
SETTINGS = [("standard", "express", "overnight"), ("home", "office", "locker"),
            ("wrapped", "plain"), ("on", "off"), ("paper", "digital")]
VALUES = [sorted(set(column)) for column in zip(*STAGES)] + SETTINGS
# Each operation has six training stems and two blind paraphrases.
WORDS = {
    "pay": "pay for the order|take payment|charge the card|capture payment|collect the money|process the payment|settle the balance|debit the buyer's account",
    "pack": "pack the parcel|box the order|package the items|pack the goods|seal the box|prepare the parcel|put everything in a carton|get the purchase ready for dispatch",
    "ship": "ship the parcel|dispatch the order|send the box|ship the goods|hand it to the courier|send the package out|start the shipment|release the parcel to the carrier",
    "deliver": "mark as delivered|confirm delivery|deliver the package|record delivery|confirm arrival|mark the parcel delivered|log that the buyer got the goods|acknowledge receipt at destination",
    "return": "request a return|start a return|send the goods back|return the order|open a return|initiate the return|arrange reverse pickup|I want to give the purchase back",
    "receive": "receive the return|check in the return|accept the returned parcel|confirm the return arrived|log returned goods|mark the parcel returned|record that our warehouse got the items back|confirm receipt from the customer",
    "cancel": "cancel the order|void the purchase|stop this order|cancel my purchase|abort the order|call off this purchase|scrap my order|I want to back out of the deal",
    "refund": "issue the refund|send the money back|refund the payment|process the refund|reimburse the customer|refund the buyer|credit the amount back to the card|give me my money back",
    "standard": "use standard shipping|switch to regular delivery|set standard speed|select normal shipping|choose basic delivery|use regular shipping|downgrade to economy postage|I can wait for ordinary mail",
    "express": "use express shipping|select express delivery|choose expedited shipping|upgrade to express|set express speed|switch to fast shipping|send it by priority mail|I need expedited service",
    "overnight": "use overnight delivery|select next day shipping|set overnight speed|choose overnight shipping|switch to next day delivery|upgrade to overnight|I need it tomorrow|make it arrive the following day",
    "home": "ship to my home|use my home address|deliver to my house|choose home delivery|send it home|select my house|route it to my residence|drop it at my apartment",
    "office": "use my office address|deliver to work|ship to my office|send it to work|select office delivery|choose my workplace|route it to my company|drop it at my desk",
    "locker": "ship to a locker|select locker delivery|use a parcel locker|send it to the locker|choose a pickup locker|deliver to a locker|leave it in a collection kiosk|I prefer a self service pickup box",
    "wrapped": "add gift wrap|wrap it as a gift|use gift wrapping|wrap the present|choose gift wrap|add wrapping paper|make it look like a present|put a bow and paper on it",
    "plain": "remove gift wrap|skip wrapping|use plain packaging|no gift wrapping|leave it unwrapped|disable gift wrap|take the ribbon off|I want it without decorative paper",
    "on": "enable alerts|turn on notifications|send status updates|activate alerts|notify me of changes|subscribe to updates|keep me posted|let me know when anything changes",
    "off": "disable alerts|turn off notifications|stop sending updates|mute alerts|unsubscribe from updates|silence notifications|keep quiet about changes|don't message me anymore",
    "paper": "print the invoice|select paper billing|use a paper receipt|send a printed invoice|choose paper invoice|include a printed receipt|I need a hard copy of the bill|mail a physical receipt",
    "digital": "email the invoice|use digital billing|send an electronic receipt|choose digital invoice|select online billing|email the receipt|send the bill to my inbox|go paperless",
}
EDGES = dict(pay={0:1}, pack={1:2}, ship={2:3}, deliver={3:4}, **{"return":{4:5}},
             receive={5:6}, cancel={0:8, 1:9, 2:9}, refund={6:7, 9:10})
EDITABLE = (range(3), range(3), range(2), range(11), range(11))


def transition(state, op):
    stage = STAGES.index(state[:4])
    if op in EDGES:
        return STAGES[EDGES[op].get(stage, stage)] + state[4:]
    for i, choices in enumerate(SETTINGS):
        if op in choices:
            if stage in EDITABLE[i]:
                return state[:4+i] + (op,) + state[5+i:]
            return state
    raise ValueError(op)


def phrases(op):
    stems = WORDS[op].split("|")
    extra = EXTRA[op].split("|")
    base = [prefix + stem + "." for prefix in ("", "Please ", "Could you please ")
            for stem in stems[:6]]
    expanded = [frame.format(stem) + "." for frame in FRAMES for stem in extra[:6]]
    return base + expanded + [stem + "." for stem in stems[6:] + extra[6:]]


def states():
    rng = random.Random(2026)
    train, test = [], []
    for stage in STAGES:
        rows = [stage + s for s in product(*SETTINGS)]
        rng.shuffle(rows)
        train.extend(rows[:56])
        test.extend(rows[56:])
    return train, test


def examples(split):
    train, test = states()
    variants = {"train":range(90), "known":(0, 1), "paraphrase":(90, 91), "followup":(92, 93)}[split]
    for state in train if split == "train" else test:
        for op in WORDS:
            target = transition(state, op)
            texts = phrases(op)
            for i in variants:
                yield state, op, i, texts[i], target


def export(root):
    root.mkdir(exist_ok=True, parents=True)
    for split in ("train", "known", "paraphrase", "followup"):
        with gzip.GzipFile(str(root / f"{split}.jsonl.gz"), "wb", mtime=0) as f:
            for before, op, variant, action, after in examples(split):
                row = dict(before=dict(zip(FIELDS, before)), action=action, after=dict(zip(FIELDS, after)),
                           operation=op, variant=variant)
                f.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    export(Path("data/jepa-v02"))
