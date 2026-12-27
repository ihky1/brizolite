"""Generate comparison tables from local measurements."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("checkpoints/prism-v0.6")
ARMS = ("ce","jepa")


def main():
    old, new, train = [json.loads((ROOT/name).read_text())
                       for name in ("baseline.json","results.json","training.json")]
    print(train["gpu"],train["parameters"])
    for arm in ARMS:
        print(arm,train[arm]["seconds"],train[arm]["head"],new[arm]["invariance"])
    print("steps | old CE, JEPA | old alias CE, JEPA | new CE, JEPA | new full path CE, JEPA")
    for n in ("1","2","3","4","6","8"):
        print(n,*(f"{100*d[a][group][n][key]:.2f}" for d,group,key in
                  ((old,"paths","exact"),(old,"control","exact"),(new,"paths","exact"),(new,"paths","path"))
                  for a in ARMS))
    causal = json.loads((ROOT.parent/"prism-v0.5/interventions-0.5.json").read_text())
    for arm in ARMS:
        for key in ("effect","downstream","exact"):
            print(arm,key,round(mean(v["rollout"][key] for v in causal[arm].values())*100,2),
                  round(mean(v[key] for v in new[arm]["causal"].values())*100,2))
    for k in train["ray"]:
        print(k, *(round(a[k]["accuracy"]*100,2) for a in
                   (train["ray"],train["ce"]["retention"],train["jepa"]["retention"])))


if __name__=="__main__":
    main()
