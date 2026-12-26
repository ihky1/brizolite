"""Recalibrate on the v6.5 calibration split and evaluate held-out families."""
import json
from pathlib import Path
import numpy as np
from safetensors.torch import load_file,save_file
from brizolite.transfer66 import examples as tasks,HELD
from brizolite.language65 import examples,CAL
from brizolite.logic61 import worlds
from experiments.calibrate65 import fit_temperature,metrics
from experiments.report64 import average

OUT = Path("runs/v66")
ARMS = ("v65","tasks","kd","full")


def gold(rows):
    return np.array([r["gold"]["logic"]=="true" for r in rows])


def main():
    data = json.loads((OUT/"results.json").read_text())
    calibration = np.r_[gold(examples("cal")),gold(worlds(CAL,"cal"))]
    truth = dict(novel=gold(tasks(True)),familiar=gold(tasks(True,True)),natural=gold(examples("test")))
    samples = {}
    for arm in ARMS:
        decisions = []
        for seed,run in data[arm].items():
            m = {k:np.asarray(v) for k,v in run["margins"].items()}
            t = fit_temperature(np.r_[m["cal"],m["logic_cal"]],calibration)
            if arm=="v65":
                t = json.loads(Path("checkpoints/nano-v6.5/results.json").read_text())["semantic"][seed]["temperature"]
            else:
                path = OUT/arm/f"joint-{seed}.safetensors"
                tmp = path.with_suffix(".tmp")
                save_file(load_file(path),tmp,metadata={"yes_no_temperature":str(t)})
                tmp.replace(path)
            run["temperature"] = t
            for key,y in truth.items():
                hit = ((m[key]>=0)==y).reshape(-1,2)
                run[key] = dict(**metrics(m[key],y,t),both=float(hit.all(1).mean()),
                                flips=float((hit[:,0]!=hit[:,1]).mean()))
                if key=="novel":
                    decisions.append(hit)
                    run[key]["families"] = dict(zip(HELD,hit.reshape(4,-1).mean(1).tolist()))
            del run["margins"]
        samples[arm] = np.asarray(decisions)
    (OUT/"summary.json").write_text(json.dumps(data,indent=2)+"\n")
    print("| Метрика, % | v6.5 | Tasks | KD | v6.6 |\n|---|---:|---:|---:|---:|")
    fields = {"novel.accuracy":"Нові правила","novel.both":"Нові правила, обидві відповіді",
        "novel.flips":"Зміна відповіді ↓","novel.ece":"ECE ↓",
        **{"novel.families."+k:k for k in HELD},
        "familiar.accuracy":"Знайомі правила, нові імена","natural.accuracy":"Фрази v6.5",
        "natural.both":"Фрази v6.5, обидві правильні","natural.flips":"Фрази v6.5, зміни ↓",
        "natural.ece":"Фрази v6.5, ECE ↓","transfer.accuracy":"Нові типи задач v5.1",
        "reword.accuracy":"Перефразування v5.1","objects.accuracy":"Об’єкти v6.4",
        "probe.extra":"Чотири факти","domains.accuracy":"Логіка на нових темах",
        "domains.tables":"Таблиці 4/4","alternate.accuracy":"Змінені правила",
        "pairs.compound":"Пари ламп","unseen.joint":"Заперечення 4/4"}
    for field,label in fields.items():
        print("|",label,"|"," | ".join(f"{average(data[a],field):.2f}" for a in ARMS),"|")
    for arm in ARMS[:-1]:
        d = (samples["full"].astype(float)-samples[arm]).mean((0,2)).reshape(4,-1)*100
        rng = np.random.default_rng(66)
        boot = np.mean([rng.choice(row,(5000,len(row))).mean(1) for row in d],axis=0)
        lo,hi = np.quantile(boot,[.025,.975])
        print(f"\nНові правила проти {arm} {d.mean():+.2f} в.п. [{lo:+.2f}, {hi:+.2f}].")


if __name__=="__main__":
    main()
