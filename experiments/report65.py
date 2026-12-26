"""Paired semantic transfer and reliability tables."""
import json
from pathlib import Path
import numpy as np
from brizolite.language65 import examples
from experiments.report64 import FIELDS, average

ARMS = ("v64","plain","semantic","retain")


def main():
    data = json.loads(Path("runs/v65/results.json").read_text())
    fields = {"natural.accuracy":"Нові теми й формулювання","natural.both":"Обидва формулювання правильні",
              "natural.flips":"Відповідь змінилася ↓",**FIELDS}
    print("| Метрика, % | v6.4 | Plain | Semantic | Retain |\n|---|---:|---:|---:|---:|")
    for key,label in fields.items():
        print("|",label,"|"," | ".join(f"{average(data[a],key):.2f}" for a in ARMS if a in data),"|")
    gold = np.array([r["gold"]["logic"]=="true" for r in examples("test")])
    def groups(arm):
        pred = np.array([r["margins"]["natural"] for r in data[arm].values()])>=0
        return (pred==gold).reshape(3,-1,16).mean(axis=(0,2))
    for target in ("semantic","retain"):
        if target not in data:
            continue
        for arm in ARMS[:2]:
            diff = 100*(groups(target)-groups(arm))
            lo,hi = np.quantile(np.random.default_rng(65).choice(diff,(5000,len(diff))).mean(1),[.025,.975])
            print(f"\nРізниця точності {target} проти {arm} {diff.mean():+.2f} в.п. [{lo:+.2f}, {hi:+.2f}].")
    print("\n| Тест | Модель | Точність, % | Впевненість, % | ECE, % | NLL | Brier |\n|---|---|---:|---:|---:|---:|---:|")
    for split in ("natural","objects","domains","alternate"):
        for arm,mode in (("v64","raw"),("v64","scaled"),("semantic","raw"),("semantic","simple"),("semantic","scaled"),
                         ("retain","raw"),("retain","scaled")):
            if arm not in data:
                continue
            vals = [average(data[arm],f"audit.{split}.{mode}.{k}") for k in ("accuracy","confidence","ece","nll","brier")]
            print(f"| {split} | {arm} {mode} | {vals[0]:.2f} | {vals[1]:.2f} | {vals[2]:.2f} | {vals[3]/100:.3f} | {vals[4]/100:.3f} |")
    for arm in data:
        print(f"\nТемператури {arm} за seed 17, 29 та 43 —",", ".join(f"{data[arm][s]['temperature']:.3f}" for s in ("17","29","43"))+".")


if __name__=="__main__":
    main()
