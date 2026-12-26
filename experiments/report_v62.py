"""Generate Markdown tables from runs/v62."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path("runs/v62")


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
        "seen.tables":"Знайомі теми, 4/4",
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
        "unseen.edits.joint":"Заперечення, серії 4/4",
        "real.tasks.banking":"Банківські наміри",
        "real.tasks.reviews":"Відгуки",
    }
    for field in ("ops","complete_tables","domains"):
        for key in data["reader"]["v61"]["17"]["domains"][field]:
            fields[f"domains.{field}.{key}"] = key + (" 4/4" if field=="complete_tables" else "")
    for kind,arms in data.items():
        print(f"\n## {kind.title()}\n")
        print("| Перевірка, % | v6.1 | Mixed | Balanced | v6.2 |")
        print("|---|---:|---:|---:|---:|")
        for path,label in fields.items():
            print("|",label,"|"," | ".join(f"{average(arms[k],path):.2f}" for k in ("v61","mixed","balanced","v62")),"|")
        print("\nВідкладені теми, різниця у відсоткових пунктах із 95% інтервалом\n")
        for arm,d in changes[kind]["domains"].items():
            for metric,label in (("accuracy","точність"),("tables","таблиці")):
                lo,hi = d[metric]["ci95"]
                print(f"- v6.2 проти {arm}, {label} {100*d[metric]['delta']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__=="__main__":
    main()
