"""Report matched scaling deltas with scenarios as the resampling unit."""
import json
from pathlib import Path
from statistics import mean
import numpy as np

from brizolite.logic61 import generate
from experiments.report_v61 import average

ROOT = Path("runs/v63")


def intervals(data,split):
    truth = np.array([r["gold"]["logic"]=="true" for r in generate("transfer" if split=="domains" else split)])
    def scores(arm):
        hits = np.array([r[split]["choices"] for r in data[arm]["runs"].values()])==truth
        groups = hits.reshape(3,-1,4,8)
        return groups.mean((0,2,3)),groups.all(2).mean((0,2))
    for small,big in zip(scores("17m"),scores("68m")):
        diff = 100*(big-small)
        sampled = np.random.default_rng(63).choice(diff,(5000,len(diff))).mean(1)
        low,high = np.quantile(sampled,[.025,.975])
        yield f"{diff.mean():+.2f} [{low:+.2f}, {high:+.2f}]"


def main():
    data = json.loads((ROOT/"results.json").read_text())
    old = json.loads(Path("checkpoints/nano-v6.2/test.json").read_text())["joint"]["mixed"]
    for row in old.values():
        row["unseen"] = row["unseen"]["edits"]
    arms = ("nano","17m","68m")
    runs = [old]+[data[arm]["runs"] for arm in arms]
    print("| Метрика, % | v6.2 Mixed | v6.3 Nano | 17M | 68M |\n|---|---:|---:|---:|---:|")
    for key,label in (("seen.accuracy","Знайомі теми"),("domains.accuracy","Нові теми"),
                      ("domains.tables","Таблиці 4/4"),("domains.complete","Запитання 8/8"),
                      ("alternate.accuracy","Перефразовані правила"),("alternate.tables","Перефразовані 4/4"),
                      ("pairs.compound","Пари ламп"),("transfer.accuracy","Нові типи задач"),
                      ("reword.accuracy","Перефразування v5.1"),("unseen.joint","Заперечення 4/4")):
        print("|",label,"|"," | ".join(f"{average(r,key):.2f}" for r in runs),"|")
    probe = json.loads((ROOT/"probe.json").read_text())
    for key,label in (("clean","Два факти"),("extra","Чотири факти"),("flips","Зміни відповіді")):
        print("|",label,"|"," | ".join(f"{average(probe[a],key):.2f}" for a in ("mixed",*arms)),"|")
    print("\n| 68M мінус 17M, в.п. | Точність | Таблиці 4/4 |\n|---|---:|---:|")
    for key,label in (("domains","Нові теми"),("alternate","Перефразування")):
        print("|",label,"|"," | ".join(intervals(data,key)),"|")
    speed = json.loads((ROOT/"latency.json").read_text())
    print("\n| Joint | Параметри | Оновлювані | Ваги, MiB | RSS після запитів / пік, MiB | 1 питання, мс | 8 питань, мс | Навчання, с | Пік GPU, MiB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        r = speed[arm]
        times = [f"{v['p50']:.2f} / {v['p95']:.2f}" for v in r["ms"].values()]
        stats = list(data[arm]["runs"].values())
        print(f"| {arm} | {r['params']} | {r['tuned']} | {r['weights_mib']:.1f} | {r['warm_mib']:.1f} / {r['peak_mib']:.1f} |",
              " | ".join(times),f"| {mean(s['seconds'] for s in stats):.2f} | {max(s['peak_mib'] for s in stats):.1f} |")


if __name__=="__main__":
    main()
