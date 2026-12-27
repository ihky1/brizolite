"""Equal weight per domain family and seed. Pair accuracy requires both actions."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("checkpoints/prism-v0.3")


def main():
    report = json.loads((ROOT/"results.json").read_text())
    print(report["pretrain"], report["parameters"], report["gpu"])
    for arm in ("ray","prism"):
        print(arm, {k:round(v["accuracy"]*100,2) for k,v in report[arm].items()})
    for n in (0,32,128,512):
        for kind in ("stock","control","novel","all"):
            rows = [r for r in report["runs"] if r["n"]==n and kind in ("all",r["kind"])]
            def score(arm,field,key):
                return mean(r[field][key]*100 for r in rows if r["arm"]==arm)
            values = [score(arm,field,key) for field,key in (("normal","accuracy"),("alternate","accuracy"),
                                                            ("normal","pair")) for arm in ("ray","prism")]
            print(n,kind,*(f"{v:.2f}" for v in values))
        for seed in sorted({r["seed"] for r in rows}):
            print("delta",seed,round(mean((1 if r["arm"]=="prism" else -1)*200*r["normal"]["accuracy"]
                                          for r in rows if r["seed"]==seed),2))


if __name__=="__main__":
    main()
