"""Reproduce the two forecasting and counterfactual tables, in percentages."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("checkpoints/prism-v0.5")


def line(name, values):
    print(name, *(f"{v*100:.2f}" for v in values))


def main():
    report = json.loads((ROOT/"results.json").read_text())
    arms = ("ce","jepa")
    print(report["gpu"],report["parameters"],[(a,report[a]["seconds"]) for a in arms])
    for split in ("known","new"):
        print(split,"length | copy | CE, JEPA for direct, rollout, path, active direct, active rollout, slot direct")
        for n in ("1","2","3","4","6","8"):
            x,y = (report[a][split]["paths"][n] for a in arms)
            assert x["direct"]["copy"]==y["direct"]["copy"]
            line(n,[x["direct"]["copy"]] +
                 [p[k]["exact"] for k in ("direct","rollout") for p in (x,y)] +
                 [p["path"] for p in (x,y)] +
                 [p[k]["changed"] for k in ("direct","rollout") for p in (x,y)] + [p["direct"]["slot"] for p in (x,y)])
        print("causal | CE, JEPA for effect, downstream, sensitivity, specificity")
        for n in ("2","3","4"):
            line(n,[report[a][split]["causal"][n][key]
                    for key in ("effect","downstream","sensitivity","specificity") for a in arms])
    for task in report["ray"]:
        line(task, [report["ray"][task]["accuracy"]]+[report[a]["retention"][task]["accuracy"] for a in arms])
    for path in sorted(ROOT.glob("interventions-*.json")):
        data = json.loads(path.read_text())
        for mode in ("direct","rollout"):
            line(f"{path.stem} {mode} effect, downstream CE JEPA",
                 [mean(item[mode][key] for item in data[a].values())
                  for key in ("effect","downstream") for a in arms])


if __name__=="__main__":
    main()
