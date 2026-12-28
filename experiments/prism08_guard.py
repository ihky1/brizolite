"""Exploratory reference checks added after inspecting v0.8 validation failures."""
import json
import re
from experiments.prism08_data import COLORS, ORD, ROOT


def unresolved(text,objects,past):
    words = set(re.findall(r"[a-z0-9]+",text.lower()))
    descriptions = [set(d.split()[2:]) for d in objects]
    colors = words.intersection(COLORS.values())
    selectors = words.intersection(set(ORD)|{"last","left","right","leftmost","rightmost",
                                              "middle","before","after","next","other","between",
                                              "1st","2nd","3rd","4th","5th","6th","7th"})
    if not past and not selectors and not colors and words.intersection(
            {"it","them","there","its","those","these","that","same","this"}):
        return True
    if len(colors)==1 and not selectors and not words.intersection({"all","both","every","remaining"}):
        color = next(iter(colors))
        return sum(color in desc for desc in descriptions)!=1
    return False


def main():
    from experiments.vprism08 import CKPT, OUT
    rows = json.loads((ROOT/"ground.json").read_text())["test"]
    threshold = json.loads((CKPT/"results.json").read_text())["tuned"]["threshold"]
    predictions = json.loads((OUT/"tuned.json").read_text())
    report = {}
    for key in ("human","ambiguous","resolved","unique"):
        n = before = after = right = lost = 0
        for r,p in zip(rows,predictions,strict=True):
            group = {"alchemy":"human","unique":"unique","rea":"rea"}.get(r["kind"])
            if not group:
                group = "ambiguous" if r["label"][0]==14 else "resolved"
            if group!=key:
                continue
            n += 1
            if p["bad"] or p["confidence"]<threshold:
                continue
            before += 1
            if unresolved(r["text"],r["objects"],r["past"]):
                lost += p["pred"]==r["label"]
                continue
            after += 1
            right += p["pred"]==r["label"]
        report[key] = dict(count=n,before=before,after=after,correct=right,lost_correct=lost)
    print(report)
    (CKPT/"guard.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
