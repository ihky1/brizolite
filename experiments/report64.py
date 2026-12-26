"""Reproduce the v6.4 comparison from per-seed decisions."""
import json
from pathlib import Path
import numpy as np
from brizolite.binding import groups
from experiments.report_v61 import average

FIELDS = {
    "objects.accuracy":"Нові об’єкти",
    "objects.binding":"Обидва об’єкти правильно за різних станів",
    "objects.stable_correct":"Правильно до і після додавання двох фактів",
    "objects.flips":"Відповідь змінилася після додавання фактів ↓",
    "objects.counter_correct":"Правильно до і після зміни цільового стану",
    "objects.complete":"Уся група 16/16",
    "probe.clean":"Тест v6.3, два факти",
    "probe.extra":"Тест v6.3, чотири факти",
    "probe.flips":"Тест v6.3, зміни відповіді ↓",
    "seen.accuracy":"Знайомі теми",
    "domains.accuracy":"Логіка на нових темах",
    "domains.tables":"Таблиці 4/4",
    "alternate.accuracy":"Перефразовані правила",
    "transfer.accuracy":"Нові типи задач",
    "reword.accuracy":"Перефразування v5.1",
    "pairs.compound":"Пари ламп",
    "unseen.joint":"Заперечення 4/4",
}


def main():
    data = json.loads(Path("runs/v64/results.json").read_text())
    print("| Метрика, % | v6.3 Nano | Контроль NLL | v6.4 |\n|---|---:|---:|---:|")
    gold = np.array([[r["gold"]["logic"]=="true" for r in g] for g in groups(True)])
    samples = {}
    for arm in ("v63","nll","binding"):
        hits = np.array([s["objects"]["choices"] for s in data[arm].values()]).reshape(3,-1,16)==gold
        samples[arm] = hits.mean(axis=(0,2))
    for key,label in FIELDS.items():
        print("|",label,"|"," | ".join(f"{average(data[a],key):.2f}" for a in samples),"|")
    for a in ("v63","nll"):
        diff = 100*(samples["binding"]-samples[a])
        low,high = np.quantile(np.random.default_rng(64).choice(diff,(5000,len(diff))).mean(1),[.025,.975])
        print(f"\nРізниця точності на нових об’єктах проти {a} {diff.mean():+.2f} в.п. [{low:+.2f}, {high:+.2f}].")


if __name__=="__main__":
    main()
