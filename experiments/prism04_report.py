"""Average equally over transfer tasks and matching adaptation seeds."""
from pathlib import Path
import json
from statistics import mean

ROOT = Path("checkpoints/prism-v0.4")


def aggregate(report, arm, n, field="normal", key="accuracy", kind=None):
    rows = {(r["seed"],r["kind"]):r[field][key] for r in report["runs"]
            if r["arm"]==arm and r["n"]==n and (kind is None or r["kind"]==kind)}
    seeds = [17] if n == 0 else [17,29,43]
    kinds = [kind] if kind else ["stock","control","novel"]
    return [100*mean(rows[s,k] for k in kinds) for s in seeds]


def main():
    report = json.loads((ROOT/"results.json").read_text())
    old = json.loads((ROOT.parent/"prism-v0.3/results.json").read_text())
    arms = [(old,"ray"),(old,"prism"),(report,"ce"),(report,"jepa")]
    print(report["gpu"],report["pretrain"])
    print("Ray, v0.3, CE, JEPA")
    for name in ("known","retention","rules"):
        print(name, *(f"{100*d[a][name]['accuracy']:.2f}" for d,a in arms))
    for name in ("reword","unseen","both"):
        print(name,"Ray, CE, JEPA",*(f"{100*report[a][name]['accuracy']:.2f}" for a in ("ray","ce","jepa")))
    for n in (0,32,128,512):
        for field,key in (("normal","accuracy"),("alternate","accuracy"),("normal","pair")):
            values = [aggregate(d,a,n,field,key) for d,a in arms]
            print(n,field,key,*(f"{mean(v):.2f}" for v in values),
                  "JEPA-CE",*(f"{j-c:+.2f}" for j,c in zip(values[3],values[2])))
    for kind in ("stock","control","novel"):
        print(kind,*(f"{mean(aggregate(d,a,512,kind=kind)):.2f}" for d,a in arms))


if __name__=="__main__":
    main()
