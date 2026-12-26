"""Render matched 3-seed benchmark tables in Markdown."""
import json
from statistics import mean

from experiments.v51 import OUT, ARMS

LABELS = {
    "transfer.accuracy":"Нові типи задач",
    "transfer.tasks.spatial":"Просторові відношення",
    "transfer.tasks.membership":"Належність до списку",
    "transfer.tasks.matching":"Збіг елементів",
    "transfer.all.change":"Новий критерій, обидві відповіді правильні при зміні",
    "transfer.all.stable":"Новий критерій, обидві відповіді правильні при збереженні",
    "reword.accuracy":"Перефразовані критерії",
    "negation.joint":"Заперечення, 4/4",
    "negation.changed_correct":"Зміна факту, 2/2",
    "negation.stable_correct":"Незмінний факт, 2/2",
    "negation.collateral":"Зайві перемикання ↓",
    "unseen.edits.joint":"Нові теми, 4/4",
    "plain.edits.joint":"Парний контроль not, 4/4",
    "embedded.edits.joint":"It is false that, 4/4",
    "real.tasks.banking":"Банківські звернення",
    "real.tasks.reviews":"Відгуки",
}


def fetch(row, key):
    for part in key.split("."):
        row = row[part]
    return row


def main():
    test, negation, changes = [json.loads((OUT/f"{name}.json").read_text())
                               for name in ("test","negation","changes")]
    for model, runs in test.items():
        print(f"\n## {model.title()}\n")
        print("| Метрика, % | v5 | v5 NLL | v5.1 NLL | Change | Stable | Обидва |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for key,label in LABELS.items():
            values = []
            for arm in ("v5","old_nll","nll","change","stable","both"):
                rows = [dict(r,negation=negation[model][arm][s]) for s,r in runs[arm].items()]
                values.append(mean(fetch(r,key) for r in rows))
            print("|",label,"|"," | ".join(f"{100*v:.2f}" for v in values),"|")
        print("\nЗміни точності на нових задачах у в.п. із парним 95% інтервалом\n")
        for arm in ARMS:
            diff = changes[model][f"v5-{arm}"]["transfer"]["accuracy"]
            lo,hi = diff["ci95"]
            print(f"- {arm} проти v5 {100*diff['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__=="__main__":
    main()
