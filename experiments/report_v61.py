"""Generate Markdown tables from runs/v61."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("runs/v61")


def average(runs,path):
    def get(row):
        for key in path.split("."):
            row = row[key]
        return row
    return mean(get(row) for row in runs.values())*100


def main():
    data = json.loads((ROOT/"test.json").read_text())
    changes = json.loads((ROOT/"changes.json").read_text())
    fields = {
        "seen.accuracy":"Знайомі теми",
        "domains.accuracy":"Відкладені теми",
        "domains.tables":"Повна таблиця, 4/4",
        "domains.complete":"Усі питання, 8/8",
        "alternate.accuracy":"Змінені запитання",
        "alternate.tables":"Змінені запитання, 4/4",
        "pairs.compound":"v6, нові пари ламп",
        "rooms.compound":"v6, кімнати",
        "nested.compound":"v6, заперечення другої умови",
        "transfer.accuracy":"v5.1, нові типи задач",
        "reword.accuracy":"v5.1, перефразування",
        "real.tasks.banking":"Банківські наміри",
        "real.tasks.reviews":"Відгуки",
    }
    for field in ("ops","domains"):
        for key in data["reader"]["v6"]["17"]["domains"][field]:
            fields[f"domains.{field}.{key}"] = key
    for kind,arms in data.items():
        print(f"\n## {kind.title()}\n")
        print("| Перевірка, % | v6 | Контроль | v6.1 |")
        print("|---|---:|---:|---:|")
        for path,label in fields.items():
            print("|",label,"|"," | ".join(f"{average(arms[k],path):.2f}" for k in ("v6","control","v61")),"|")
        print("\nВідкладені теми, різниця у відсоткових пунктах із 95% інтервалом\n")
        for arm,d in changes[kind]["domains"].items():
            lo,hi = d["accuracy"]["ci95"]
            print(f"- v6.1 проти {arm} {100*d['accuracy']['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__=="__main__":
    main()
