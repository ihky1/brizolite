"""Generate v6 tables from saved predictions summaries with stdlib only."""
import json
from pathlib import Path
from statistics import mean

METRICS = {
    "pairs.atomic":"Окремі факти",
    "pairs.compound":"Нові пари, AND та OR",
    "pairs.both":"Нові пари, обидві складені відповіді правильні",
    "pairs.complete":"Нові пари, усі чотири правильні",
    "wording.compound":"Новий опис правил",
    "rooms.compound":"Назви кімнат",
    "nested.compound":"Заперечення другої умови",
    "transfer.accuracy":"Нові типи задач v5.1",
    "transfer.tasks.spatial":"Просторові відношення",
    "transfer.tasks.membership":"Належність до списку",
    "transfer.tasks.matching":"Збіг елементів",
    "transfer.all.change":"Обидві правильні при зміні критерію",
    "reword.accuracy":"Перефразування v5.1",
    "unseen.edits.joint":"Заперечення на нових темах, 4/4",
    "real.tasks.banking":"Банківські наміри",
    "real.tasks.reviews":"Відгуки",
    "negation.joint":"Знайомі заперечення, 4/4",
}


def fetch(row,key):
    for part in key.split("."):
        row = row[part]
    return row


def main():
    root = Path("runs/v6")
    results, changes = [json.loads((root/f"{s}.json").read_text()) for s in ("test","changes")]
    if (root/"negation.json").exists():
        for kind, arms in json.loads((root/"negation.json").read_text()).items():
            for arm, runs in arms.items():
                for seed, row in runs.items():
                    results[kind][arm][seed]["negation"] = row
    for kind, arms in results.items():
        print(f"\n## {kind.title()}\n")
        print("| Перевірка, % | v5.1 | Atomic | v6 |")
        print("|---|---:|---:|---:|")
        for key,label in METRICS.items():
            if key.split(".")[0] not in arms["v51"]["17"]:
                continue
            values = [mean(fetch(r,key) for r in runs.values()) for runs in arms.values()]
            print("|",label,"|"," | ".join(f"{100*v:.2f}" for v in values),"|")
        print("\nЗміни точності у в.п. із парним 95% інтервалом\n")
        for split in ("pairs","transfer"):
            for arm, stats in changes[kind][split].items():
                d = stats["accuracy"]
                lo,hi = d["ci95"]
                print(f"- {split}, v6 проти {arm} {100*d['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__=="__main__":
    main()
