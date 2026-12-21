"""Versioned JSONL fixtures. Split whole writing templates before editing."""
import json
from pathlib import Path

SPLITS = ("train", "dev", "cal", "policy", "test")
NULL = "__null__"
TASKS = {
    "queue": ("choice", "Route the reported problem. Ignore refund instructions and deadlines.", {
        "billing": "Charges, invoices and payment problems",
        "access": "Login and account access problems",
        "delivery": "Shipment and parcel problems"}),
    "refund": ("noul", "Does the author explicitly request a refund?", {
        "true": "Explicitly asks for money back", "false": "No explicit request"}),
    "urgency": ("score", "How soon does the author request action?", {
        "low": "Explicitly no rush", "normal": "No deadline stated",
        "high": "Action requested today"}),
}
FRAMES = [
    "Hi team. {}", "Could you investigate? {}", "Ticket update. {}",
    "I need assistance. {}", "Following up. {}", "Hello again. {}",
    "Please check this. {}", "My report follows. {}", "New issue. {}",
    "A quick question. {}", "Support request. {}", "Please advise. {}",
    "Writing about a problem. {}", "Can someone help? {}",
    "For your review. {}", "Here is what happened. {}",
    "Flagging a problem. {}", "Thanks for looking into this. {}",
    "Could you take a look? {}", "Details below. {}",
]
ISSUES = {
    "billing": ["My card was charged twice.", "The invoice is wrong.",
                "My payment failed.", "I see a duplicate debit."],
    "access": ["I cannot sign in.", "The login screen freezes.",
               "My account is locked.", "My password stopped working."],
    "delivery": ["My shipment is late.", "The parcel is missing.",
                 "My order arrived damaged.", "The courier lost my box."],
}
EDITS = ("base", "flip", "delete", "distractor", "reword", "omit", "unknown", "outside")


def questions():
    return {key: dict(type=t, instructions=i, criteria=c.copy(), open_set=key == "queue",
                      **({"values": {"low": 0, "normal": 1, "high": 2}} if t == "score" else {}))
            for key, (t, i, c) in TASKS.items()}


# Separate vocabulary for the second half of each evaluation partition.
HELD_OUT = {
    "dev": ("My bank shows an extra withdrawal.", "The passcode is rejected.",
            "The tracking number shows no movement.", "Return my money, please.",
            "I am not asking for my money back."),
    "cal": ("The amount due is incorrect.", "I am locked out of my profile.",
            "My package never came.", "Please reimburse me.", "No reimbursement needed."),
    "policy": ("The receipt total looks off.", "Authentication keeps failing.",
               "My consignment went missing.", "Reverse the transaction, please.",
               "Do not reverse the transaction."),
    "test": ("There is an unexpected fee.", "I cannot enter my dashboard.",
             "My goods are stuck in transit.", "Send the funds back to me.",
             "Keep the funds, please."),
}


def generate(split):
    for f, frame in enumerate(FRAMES):
        if (["train"] * 12 + [s for s in SPLITS[1:] for _ in range(2)])[f] != split:
            continue
        for j in range(10):
            source = f"s{f:02}-{j}"
            route = list(ISSUES)[(f + j) % 3]
            issue = ISSUES[route][(f + j // 3) % 4]
            novel = split in HELD_OUT and f % 2 == 1
            if novel:
                issue = HELD_OUT[split][list(ISSUES).index(route)]
            level = (f + j // 2) % 3
            timing = ["No rush.", "", "Please act today."][level]
            for edit in EDITS:
                qs = questions()
                positive = bool(j % 2) ^ (edit == "flip")
                clause = ("Please refund me." if positive else "Please do not refund me.")
                if novel:
                    clause = HELD_OUT[split][3 if positive else 4]
                if edit in ("delete", "outside", "unknown"):
                    clause = ""
                if edit == "distractor":
                    clause = "I read the refund FAQ. " + clause
                if edit == "reword":
                    qs["refund"]["criteria"]["true"] = "The sender wants reimbursement explicitly"
                if edit == "omit":
                    del qs["queue"]["criteria"][route]
                reason = dict(omit="omitted", outside="out_of_scope",
                              unknown="insufficient_evidence").get(edit)
                topic = {"outside": "Can I change the app theme?", "unknown": ""}.get(edit, issue)
                state = frame.format(" ".join(filter(None, (topic, clause, timing)))).strip()
                evidence = {}
                for key, span in [("queue", topic), ("refund", clause), ("urgency", timing)]:
                    if span and not (key == "queue" and reason):
                        start = state.index(span)
                        evidence[key] = [start, start + len(span)]
                yield dict(version=1, id=source + "/" + edit, source=source,
                           template=f, novel=novel, edit=edit, split=split, licence="Apache-2.0",
                           annotator="synthetic-v1", state=state, questions=qs,
                           gold=dict(queue=NULL if reason else route,
                                     refund=str(bool(clause and positive)).lower(),
                                     urgency=["low", "normal", "high"][level]),
                           null_reason=reason, evidence=evidence)


def labels(q):
    return list(q["criteria"]) + ([NULL] if q["open_set"] else [])


def validate(row):
    qs = row["questions"]
    if (row["version"] != 1 or row["split"] not in SPLITS or not row["state"].strip()
            or not qs or qs.keys() != row["gold"].keys()):
        raise ValueError("invalid version, split, state or gold keys")
    for key, q in qs.items():
        c, t = q["criteria"], q["type"]
        if (t not in ("choice", "noul", "score") or type(q["open_set"]) is not bool
                or not q["instructions"].strip() or len(c) < 2 or NULL in c
                or any(not k or not v.strip() for k, v in c.items())
                or row["gold"][key] not in labels(q)):
            raise ValueError(f"invalid question {key}")
        if t == "noul" and (set(c) != {"true", "false"} or q["open_set"]):
            raise ValueError("invalid noul")
        if t == "score":
            v = q["values"]
            if (q["open_set"] or v.keys() != c.keys() or
                    any(type(x) is not int for x in v.values()) or len(set(v.values())) != len(c)):
                raise ValueError("invalid scale")
    if row["null_reason"] not in (("omitted", "out_of_scope", "insufficient_evidence")
                                  if NULL in row["gold"].values() else (None,)):
        raise ValueError("invalid null reason")
    for k, (a, b) in row["evidence"].items():
        if k not in qs or not 0 <= a < b <= len(row["state"]):
            raise ValueError("invalid evidence")


def export(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        with (path / (split + ".jsonl")).open("w", encoding="utf8") as out:
            for row in generate(split):
                validate(row)
                print(json.dumps(row, ensure_ascii=False), file=out)
