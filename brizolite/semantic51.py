"""Balanced mixtures of four polarity constructions for Nano v5.1."""

from .semantic import TRAIN, UNSEEN, quartets

# Each string encodes affirmative | negative. Each axis has two new pairs.
PAIRS = {
    "refund": (
        ("Please reimburse me.|Please don't reimburse me.", "I want my money back.|I want no money back."),
        ("Please replace my unit.|Please don't replace my unit.", "I want another unit.|I want no replacement.")),
    "permission": (
        ("Users can edit.|Users can't edit.", "Edits are permitted.|Edits are prohibited."),
        ("Users can share.|Users can't share.", "Sharing is permitted.|Sharing is forbidden.")),
    "schedule": (
        ("We'll meet online.|We won't meet online.", "The meeting is virtual.|The meeting is entirely in person."),
        ("We'll meet on Monday.|We won't meet on Monday.", "We meet on Monday.|We meet on Tuesday instead of Monday.")),
    "availability": (
        ("It's in stock.|It isn't in stock.", "Some units remain.|No units remain."),
        ("Delivery is free.|Delivery isn't free.", "Shipping costs nothing.|Shipping costs five dollars.")),
    "delivery": (
        ("It has arrived.|It hasn't arrived.", "The parcel reached me.|The parcel has yet to reach me."),
        ("I've paid for it.|I haven't paid for it.", "The invoice is settled.|The invoice remains unpaid.")),
    "library": (
        ("I borrowed the book.|I didn't borrow the book.", "I borrowed the book.|I never borrowed the book."),
        ("I reserved the film.|I didn't reserve the film.", "I reserved the film.|I never reserved the film.")),
    "travel": (
        ("I've booked a flight.|I haven't booked a flight.", "I have a flight reservation.|I have no flight reservation."),
        ("I've booked a hotel.|I haven't booked a hotel.", "I have a hotel reservation.|I have no hotel reservation.")),
    "app": (
        ("It supports widgets.|It doesn't support widgets.", "Widget support is present.|Widget support is absent."),
        ("It supports exports.|It doesn't support exports.", "Export support is present.|Export support is absent.")),
    "garden": (
        ("I watered the plants.|I didn't water the plants.", "I watered the plants.|I never watered the plants."),
        ("I mowed the lawn.|I didn't mow the lawn.", "I mowed the lawn.|I never mowed the lawn.")),
    "event": (
        ("Guests can bring food.|Guests can't bring food.", "Food is allowed.|Food is banned."),
        ("Guests can take photos.|Guests can't take photos.", "Photography is allowed.|Photography is banned.")),
}


def diverse():
    for group in quartets():
        task = group[0]["template"]
        i = int(group[0]["source"].split("-")[-1])
        axis = i % 2
        forms = []
        for j in range(2):
            # All 16 combinations occur for every axis, order and stable label.
            form = (i // 8 + j * (i // 32)) % 4
            if form < 2:
                pattern = TRAIN[task][j][form]
                forms.append([pattern.format(n=n) for n in (""," not")])
            else:
                forms.append(PAIRS[task][j][form-2].split("|"))
        prefix = group[0]["state"].split(": ",1)[0]
        for k,r in enumerate(group):
            parts = [pair[int(k>=2 if j==axis else not (i&2))] for j,pair in enumerate(forms)]
            r["state"] = prefix+": "+" ".join(parts[::-1] if i&4 else parts)
            r["annotator"] = "semantic-v51"
        yield group


def embedded(wrap=True):
    """Unseen construction on unseen v5 topics. No repeated prefix variants."""
    for group in quartets(True):
        index = int(group[0]["source"].split("-")[-1])
        if index >= 8:
            continue
        task = group[0]["template"]
        axis = index % 2
        for variant in (0,1):
            result = []
            for k, row in enumerate(group):
                clauses = []
                for j, patterns in enumerate(UNSEEN[task]):
                    fact = patterns[variant].format(n="").lower()
                    negative = k >= 2 if j == axis else not (index & 2)
                    if wrap:
                        clauses.append(("It is false that " if negative else "It is true that ") + fact)
                    else:
                        clauses.append(patterns[variant].format(n=" not" if negative else ""))
                source = f"embedded-{task}-{index}-{variant}"
                result.append(dict(row, source=source, id=f"{source}/{k}",
                                   state=" ".join(clauses[::-1] if index&4 else clauses)))
            yield result
