"""Aggregate paired results, keeping the seed as the unit of replication."""
import json
from statistics import mean, stdev
from experiments.prism_bench import ROOT


def main():
    report = json.loads((ROOT/"results.json").read_text())
    print({k:v for k,v in report.items() if k != "runs"})
    runs = {(r["arm"],r["seed"]):r for r in report["runs"]}
    arms = ("base", "ray", "prism")
    seeds = (17, 29, 43)
    for name, scores in runs["base",17]["scores"].items():
        for key in ("accuracy","pair"):
            if key not in scores:
                continue
            values = [[100*runs[a,s]["scores"][name][key] for s in seeds] for a in arms]
            delta = [p-r for p,r in zip(values[2], values[1])]
            print(name, key, *(f"{mean(v):.2f}±{stdev(v):.2f}" for v in values),
                  "delta", f"{mean(delta):+.2f}", *(f"{v:+.2f}" for v in delta))
    for arm in arms[1:]:
        print(arm, "seconds", mean(runs[arm,s]["seconds"] for s in seeds))


if __name__ == "__main__":
    main()
